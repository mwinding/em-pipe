#!/bin/bash
# Janelia render's intensity correction (saalfeldlab/render, newsolver, DistributedIntensityCorrectionSolver),
# unmodified, on one slab exported by export_tiles.py. All in this job, on its compute node, nothing left running:
#   1. MongoDB and render-ws (Jetty) from the published render-ws-with-mongodb image (setup_render.sbatch), listening
#      on 127.0.0.1 only, on free ports, with their data and logs in EXPORT_DIR/render_ws_<job>/;
#   2. render's own clients (built at the pinned commit) create the stack STACK, import EXPORT_DIR/tilespecs.json
#      and complete it;
#   3. DistributedIntensityCorrectionSolver STACK -> STACK_ic with the options given after STACK (render's defaults
#      for everything not given);
#   4. both stacks' resolved tiles (tile specs; the corrected one with each tile's LinearIntensityMap8BitFilter)
#      written to EXPORT_DIR/resolved_STACK.json and resolved_STACK_ic.json; then both servers are stopped.
# Usage (from the em-pipe clone):
#   sbatch [--mem ... --cpus-per-task ...] dev/2026-12_render_intensity/scripts/render_ic.sbatch RENDER_DIR EXPORT_DIR \
#       STACK [solver options, e.g. --zDistance 1 --blockSizeZ 256 --threadsWorker 4 --threadsGlobal 1]
# RENDER_IC_XMX: the client JVM's heap (default 900g). render's matcher keeps 64 x 64 match arrays per tile pair, each
# as long as the pair's overlap in pixels at the render scale, so a tile against itself in the next slice needs
# about 4096 x 3 x 8 bytes per overlap pixel (35h 2 x 2 tiles at scale 0.1: ~175 GB per pair being matched).

#SBATCH --job-name=render-ic
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=1000G
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%x-%j.out

set -eo pipefail
RDIR=${1:?usage: render_ic.sbatch RENDER_DIR EXPORT_DIR STACK [solver options]}
EXPORT=${2:?export folder}
STACK=${3:?stack name}
shift 3
OWNER=emtest
PROJECT=slabs
XMX=${RENDER_IC_XMX:-900g}

if ! type ml >/dev/null 2>&1; then source /etc/profile >/dev/null 2>&1 || true; fi
ml Apptainer
RDIR=$(readlink -f "$RDIR")
EXPORT=$(readlink -f "$EXPORT")
SIF="$RDIR/render-ws-with-mongodb.sif"
JAR=$(ls "$RDIR"/render/render-ws-java-client/target/render-ws-java-client-*-standalone.jar)
[ -f "$EXPORT/tilespecs.json" ] || { echo "$EXPORT/tilespecs.json not found: run export_tiles.py first" >&2; exit 1; }

RUN="$EXPORT/render_ws_${SLURM_JOB_ID:-local}"
mkdir -p "$RUN/db" "$RUN/jetty_logs" "$RUN/jetty_work" "$RUN/tmp"

free_port() {   # a port nothing on this node listens on
    local p
    for p in $(shuf -i 20000-60000 -n 100); do
        if ! (exec 3<>"/dev/tcp/127.0.0.1/$p") 2>/dev/null; then echo "$p"; return 0; fi
    done
    return 1
}
MPORT=$(free_port)
JPORT=$(free_port)
[ "$MPORT" != "$JPORT" ] || JPORT=$(free_port)
# render-ws's MongoDB address (render-ws DbConfig: servers=host[:port],...)
printf 'servers=127.0.0.1:%s\n' "$MPORT" > "$RUN/render-db.properties"

# The image unpacked once on the node (without squashfuse every exec of the SIF would unpack it again), removed at the
# end of the job.
SANDBOX=$(mktemp -d "${TMPDIR:-/tmp}/render-ws-sandbox.XXXXXX")
cleanup() {
    kill ${JPID:-} ${MPID:-} 2>/dev/null || true
    wait 2>/dev/null || true
    chmod -R u+w "$SANDBOX" 2>/dev/null || true
    rm -rf "$SANDBOX"
}
trap cleanup EXIT
apptainer build --force --sandbox "$SANDBOX" "$SIF"

DEPLOY=/var/www/render/deploy
APP=(apptainer exec --cleanenv
     --bind "$RDIR" --bind "$EXPORT" --bind "$RUN/tmp:/tmp"
     --bind "$RUN/jetty_logs:$DEPLOY/jetty_base/logs" --bind "$RUN/jetty_work:$DEPLOY/jetty_base/work"
     --bind "$RUN/render-db.properties:$DEPLOY/jetty_base/resources/render-db.properties"
     "$SANDBOX")
JAVA_BIN=$("${APP[@]}" bash -c "ls -d $DEPLOY/*jdk*/bin/java")
JETTY_START=$("${APP[@]}" bash -c "ls $DEPLOY/jetty-home-*/start.jar")

"${APP[@]}" mongod --dbpath "$RUN/db" --bind_ip 127.0.0.1 --port "$MPORT" --wiredTigerCacheSizeGB 4 \
    --logpath "$RUN/mongod.log" &
MPID=$!
"${APP[@]}" bash -c "cd $DEPLOY/jetty_base && exec $JAVA_BIN -Xms8g -Xmx8g -server -Djava.awt.headless=true \
    -Djava.io.tmpdir=/tmp -jar $JETTY_START jetty.http.host=127.0.0.1 jetty.http.port=$JPORT" > "$RUN/jetty.log" 2>&1 &
JPID=$!

BASE="http://127.0.0.1:$JPORT/render-ws/v1"
for i in $(seq 1 300); do
    curl -sf --max-time 20 -o /dev/null "$BASE/owners" && break
    kill -0 $JPID 2>/dev/null || { echo "render-ws stopped; see $RUN/jetty.log" >&2; exit 1; }
    sleep 1
done
curl -sf --max-time 20 -o /dev/null "$BASE/owners" || { echo "render-ws did not answer" >&2; exit 1; }
echo "render-ws at $BASE (MongoDB port $MPORT), server state in $RUN"

client() {   # client() CLASS ARGS...: one of render's clients, in the image's JDK
    local cls=$1; shift
    "${APP[@]}" "$JAVA_BIN" -Xmx"$XMX" -Djava.awt.headless=true -Djava.io.tmpdir=/tmp -cp "$JAR" "$cls" \
        --baseDataUrl "$BASE" --owner "$OWNER" --project "$PROJECT" "$@"
}
client org.janelia.render.client.StackClient --stack "$STACK" --action CREATE \
    --stackResolutionX 8 --stackResolutionY 8 --stackResolutionZ 8
client org.janelia.render.client.ImportJsonClient --stack "$STACK" "$EXPORT/tilespecs.json"
client org.janelia.render.client.StackClient --stack "$STACK" --action SET_STATE --stackState COMPLETE

t0=$(date +%s)
client org.janelia.render.client.newsolver.DistributedIntensityCorrectionSolver --stack "$STACK" \
    --targetStack "${STACK}_ic" --completeTargetStack "$@"
echo "intensity correction: $(( $(date +%s) - t0 )) s"

for s in "$STACK" "${STACK}_ic"; do
    curl -sf "$BASE/owner/$OWNER/project/$PROJECT/stack/$s/resolvedTiles" -o "$EXPORT/resolved_$s.json.tmp"
    mv "$EXPORT/resolved_$s.json.tmp" "$EXPORT/resolved_$s.json"
    curl -sf "$BASE/owner/$OWNER/project/$PROJECT/stack/$s" -o "$EXPORT/stack_$s.json"
done
printf '{"render_dir": "%s", "jar": "%s", "stack": "%s", "options": "%s", "seconds": %s}\n' "$RDIR" "$JAR" "$STACK" \
    "$*" "$(( $(date +%s) - t0 ))" > "$EXPORT/solve_${STACK}.json"
echo "written: $EXPORT/resolved_${STACK}_ic.json"
