#!/usr/bin/env python
"""Run one segment of a long OpenMM simulation, then stop cleanly.

BMB 961 (ML4MD) Spring 2027, Week 6: campaign runner template.

One call = one segment. A replica directory holds everything:

    system.xml        serialized OpenMM System (from the preparation notebook)
    topology.pdb      topology + reference coordinates
    start.xml         equilibrated State (positions, velocities, box) for segment 1
    segments.log      one line per *completed* segment (written last = commit point)
    seg_0001.dcd      trajectory of segment 1 (one file per segment, never appended)
    seg_0001.csv      energies, temperature, volume, density, speed for segment 1
    seg_0001.chk      checkpoint at the end of segment 1 (exact restart, same hardware)
    seg_0001.xml      State XML at the end of segment 1 (portable restart)
    seg_0001.gpu      name of the device that wrote seg_0001.chk
    COMPLETE          created when the target length is reached

Rules this script follows (each one is a lesson from Week 6):
  * A segment counts only after its line is in segments.log. A segment killed
    before then is rerun from the previous checkpoint and its files are overwritten.
  * The run stops at a multiple of the DCD interval, before the time budget runs out,
    and the budget is never longer than the remaining Slurm walltime.
  * Restart from the checkpoint when the hardware matches; otherwise fall back to the
    State XML (positions, velocities, box, step count kept; random-number state lost).

Units: OpenMM units (nm, ps, kJ/mol, K, bar). Timestep in fs on the command line.
"""
import argparse, os, signal, socket, subprocess, sys, time
from datetime import datetime

import openmm as mm
import openmm.app as app
import openmm.unit as u

WATER = {"HOH", "WAT", "TIP3", "TIP3P", "SOL", "TIP4", "OPC"}

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("replica_dir")
p.add_argument("--hours", type=float, default=4.0, help="segment length in hours (upper bound)")
p.add_argument("--margin-min", type=float, default=10.0, help="stop this many minutes before the budget ends")
p.add_argument("--target-ns", type=float, default=None, help="total simulated length for this replica (ns)")
p.add_argument("--timestep-fs", type=float, default=4.0)
p.add_argument("--temperature", type=float, default=300.0, help="K")
p.add_argument("--friction", type=float, default=1.0, help="1/ps")
p.add_argument("--dcd-ps", type=float, default=100.0, help="ps between trajectory frames")
p.add_argument("--csv-ps", type=float, default=10.0, help="ps between CSV lines")
p.add_argument("--seed", type=int, default=1, help="replica seed (different for every replica)")
p.add_argument("--platform", default="CUDA")
p.add_argument("--precision", default="mixed")
args = p.parse_args()

os.chdir(args.replica_dir)
t_start = time.time()


def log(msg):
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


# ---------------------------------------------------------------- time budget
def slurm_seconds_left():
    """Seconds until this Slurm job's walltime ends, or None outside Slurm."""
    job = os.environ.get("SLURM_JOB_ID")
    if not job:
        return None
    try:
        out = subprocess.run(["squeue", "-h", "-j", job, "-o", "%L"],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        # %L is [days-]hours:minutes:seconds, or minutes:seconds
        days, _, hms = out.rpartition("-")
        parts = [int(x) for x in hms.split(":")]
        while len(parts) < 3:
            parts.insert(0, 0)
        return (int(days) if days else 0) * 86400 + parts[0] * 3600 + parts[1] * 60 + parts[2]
    except Exception as e:  # never let the budget check kill the run; fall back to --hours
        log(f"could not read Slurm time left ({e}); using --hours only")
        return None

budget_s = args.hours * 3600
left = slurm_seconds_left()
if left is not None and left < budget_s:
    log(f"Slurm walltime left ({left/3600:.2f} h) is shorter than --hours; using it")
    budget_s = left
stop_at = t_start + budget_s - args.margin_min * 60

stop_requested = False
def on_signal(signum, frame):  # Slurm sends SIGTERM shortly before it kills the job
    global stop_requested
    stop_requested = True
    log(f"received signal {signum}; stopping after the current chunk")
signal.signal(signal.SIGTERM, on_signal)
signal.signal(signal.SIGUSR1, on_signal)

# ---------------------------------------------------------------- which segment
if os.path.exists("COMPLETE"):
    log("COMPLETE exists; nothing to do")
    sys.exit(0)
done = [line.split() for line in open("segments.log")] if os.path.exists("segments.log") else []
done = [d for d in done if d and not d[0].startswith("#")]
seg = len(done) + 1
prev = f"seg_{seg-1:04d}"
name = f"seg_{seg:04d}"
for ext in (".dcd", ".csv", ".chk", ".xml", ".gpu"):
    if os.path.exists(name + ext):
        log(f"{name}{ext} exists but {name} is not in segments.log (killed earlier?); overwriting")

# ---------------------------------------------------------------- build the simulation
dt = args.timestep_fs * u.femtoseconds
steps_per_frame = int(round(args.dcd_ps * u.picoseconds / dt))
steps_per_csv = int(round(args.csv_ps * u.picoseconds / dt))
if steps_per_frame % steps_per_csv:
    sys.exit("--dcd-ps must be a multiple of --csv-ps")

system = mm.XmlSerializer.deserialize(open("system.xml").read())
topology = app.PDBFile("topology.pdb").topology

# Check that a long timestep is safe: H-bond constraints and heavier (repartitioned) solute hydrogens.
# Water hydrogens are not repartitioned (rigid water), so they are skipped.
if args.timestep_fs > 2.0:
    h_mass = [system.getParticleMass(a.index).value_in_unit(u.dalton) for a in topology.atoms()
              if a.element is not None and a.element.symbol == "H" and a.residue.name not in WATER]
    lightest = min(h_mass) if h_mass else None
    if system.getNumConstraints() == 0 or (lightest is not None and lightest < 1.5):
        sys.exit(f"a {args.timestep_fs} fs timestep needs H-bond constraints and hydrogen mass repartitioning "
                 f"(solute H about 3 Da); found {system.getNumConstraints()} constraints, lightest solute H {lightest} Da")
if not any(isinstance(f, (mm.MonteCarloBarostat, mm.MonteCarloAnisotropicBarostat, mm.MonteCarloFlexibleBarostat))
           for f in system.getForces()):
    log("WARNING: no barostat in system.xml; this is an NVT run")

integrator = mm.LangevinMiddleIntegrator(args.temperature * u.kelvin, args.friction / u.picosecond, dt)
integrator.setRandomNumberSeed(args.seed * 100000 + seg)  # only matters if no checkpoint is restored
for f in system.getForces():
    if isinstance(f, mm.MonteCarloBarostat):
        f.setRandomNumberSeed(args.seed * 100000 + seg + 50000)

platform = mm.Platform.getPlatformByName(args.platform)
gpu = args.platform in ("CUDA", "OpenCL", "HIP")
sim = app.Simulation(topology, system, integrator, platform, {"Precision": args.precision} if gpu else {})
device = platform.getPropertyValue(sim.context, "DeviceName") if gpu else f"{args.platform}@{socket.gethostname()}"

# ---------------------------------------------------------------- restore state
if seg == 1:
    sim.context.setState(mm.XmlSerializer.deserialize(open("start.xml").read()))
    sim.context.setTime(0)
    sim.currentStep = 0
    source = "start.xml"
else:
    source = None
    same_device = os.path.exists(prev + ".gpu") and open(prev + ".gpu").read().strip() == device
    if not os.path.exists(prev + ".chk"):
        log(f"{prev}.chk not found; using State XML")
    elif not same_device:
        log(f"{prev}.chk was written on a different device; using State XML")
    else:
        try:
            sim.loadCheckpoint(prev + ".chk")
            source = "checkpoint"
        except Exception as e:
            log(f"checkpoint did not load ({e}); using State XML")
    if source is None:
        # setState restores positions, velocities, box vectors, time, step count and parameters.
        # It does NOT restore the integrator/barostat random-number state, so the noise from here on differs.
        sim.context.setState(mm.XmlSerializer.deserialize(open(prev + ".xml").read()))
        source = "state_xml"

step0 = sim.currentStep
last_end = int(done[-1][2]) if done else 0
if step0 != last_end:
    sys.exit(f"restored step {step0} does not match end step {last_end} in segments.log; refusing to continue")
target_steps = int(round(args.target_ns * u.nanoseconds / dt)) if args.target_ns else None
log(f"{name}: start step {step0} ({step0*args.timestep_fs*1e-6:.3f} ns) from {source} on {device}")

# ---------------------------------------------------------------- run
dcd = app.DCDReporter(name + ".dcd", steps_per_frame)  # a new file every segment, never append
csv = app.StateDataReporter(name + ".csv", steps_per_csv, step=True, time=True, potentialEnergy=True,
                            kineticEnergy=True, temperature=True, volume=True, density=True, speed=True)
sim.reporters += [dcd, csv]
t_run = time.time()
chunk_s = 0.0
while not stop_requested:
    remaining = None if target_steps is None else target_steps - sim.currentStep
    if remaining is not None and remaining <= 0:
        break
    if time.time() + 1.5 * chunk_s > stop_at:  # the next chunk would not finish before the deadline
        break
    t0 = time.time()
    sim.step(steps_per_frame if remaining is None else min(steps_per_frame, remaining))
    chunk_s = time.time() - t0

# ---------------------------------------------------------------- commit
sim.reporters.clear()
dcd._out.close()  # flush trajectory and CSV to disk before declaring the segment done
csv._out.close()
sim.saveCheckpoint(name + ".chk")  # OpenMM writes checkpoints atomically
state = sim.context.getState(getPositions=True, getVelocities=True, getParameters=True, getIntegratorParameters=True)
with open(name + ".xml.tmp", "w") as f:
    f.write(mm.XmlSerializer.serialize(state))
os.replace(name + ".xml.tmp", name + ".xml")
with open(name + ".gpu", "w") as f:
    f.write(device + "\n")

step1 = sim.currentStep
wall = time.time() - t_run
ns = (step1 - step0) * args.timestep_fs * 1e-6
ns_day = ns / (wall / 86400) if wall > 0 else 0.0
total = step1 * args.timestep_fs * 1e-6
if not os.path.exists("segments.log"):
    with open("segments.log", "w") as f:
        f.write("# segment start_step end_step ns_segment ns_total wall_s ns_per_day restart_from device host slurm_job finished\n")
with open("segments.log", "a") as f:  # the commit point
    f.write(f"{seg} {step0} {step1} {ns:.4f} {total:.4f} {wall:.0f} {ns_day:.1f} {source} {device.replace(' ', '_')} "
            f"{socket.gethostname()} {os.environ.get('SLURM_JOB_ID', '-')} {datetime.now():%Y-%m-%dT%H:%M:%S}\n")
log(f"{name}: {ns:.3f} ns in {wall/3600:.2f} h ({ns_day:.0f} ns/day); total {total:.3f} ns")

for old in range(1, seg - 2):  # keep the last three checkpoints; State XML files are small and kept
    if os.path.exists(f"seg_{old:04d}.chk"):
        os.remove(f"seg_{old:04d}.chk")

if target_steps is not None and step1 >= target_steps:
    with open("COMPLETE", "w") as f:
        f.write(f"reached {args.target_ns} ns at {datetime.now():%Y-%m-%dT%H:%M:%S}\n")
    log("target reached; wrote COMPLETE")
