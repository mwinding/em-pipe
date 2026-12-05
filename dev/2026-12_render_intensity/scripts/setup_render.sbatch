#!/bin/bash
# Janelia render (saalfeldlab/render, GPL-2.0), unmodified, for the render intensity test: run, never copied into
# em-pipe. Sets up a folder outside the repository with
#   render-ws-with-mongodb.sif   the published render-ws + MongoDB image (Jetty 10, render-ws, MongoDB 6.0.4, JDK 21),
#                                pulled by digest from ghcr.io/janeliascicomp/render-ws-with-mongodb (tag 1.0.9)
#   maven-temurin21.sif          Maven 3.9.9 with JDK 21 (render's build needs Java 21), for the client build only
#   render/                      a clone of render checked out at COMMIT (detached, no local changes)
#   render/render-ws-java-client/target/render-ws-java-client-*-standalone.jar   the clients, built at COMMIT
#   setup.json                   what was set up: image digests, commit, jar sha256
# Usage (from the em-pipe clone, on a compute node; needs internet access and the Apptainer module):
#   sbatch dev/2026-12_render_intensity/scripts/setup_render.sbatch RENDER_DIR [COMMIT]

#SBATCH --job-name=render-setup
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out

set -eo pipefail
DIR=${1:?usage: setup_render.sbatch RENDER_DIR [COMMIT]}
# newsolver branch head on 5 Dec 2026 ("bump render-ws-with-mongodb version to 1.0.9", 3 Dec 2026)
COMMIT=${2:-75c63a18b911da345619e0262d1b5410c97a3ae1}
SERVER_IMAGE=docker://ghcr.io/janeliascicomp/render-ws-with-mongodb@sha256:f60e494c436120d77bfb6f0e567db096c5d38352fc6242a05ad3bf0fab236c7a
BUILD_IMAGE=docker://maven@sha256:4f991cd094285b7e67afeaab05d21bae63bfc81ac94a7c2527dff13851d3188c

if ! type ml >/dev/null 2>&1; then source /etc/profile >/dev/null 2>&1 || true; fi
ml Apptainer
mkdir -p "$DIR"
DIR=$(readlink -f "$DIR")
export APPTAINER_CACHEDIR="$DIR/apptainer_cache"

[ -f "$DIR/render-ws-with-mongodb.sif" ] || apptainer pull "$DIR/render-ws-with-mongodb.sif" "$SERVER_IMAGE"
[ -f "$DIR/maven-temurin21.sif" ] || apptainer pull "$DIR/maven-temurin21.sif" "$BUILD_IMAGE"

if [ ! -d "$DIR/render/.git" ]; then
    git clone --quiet https://github.com/saalfeldlab/render.git "$DIR/render"
fi
git -C "$DIR/render" fetch --quiet origin
git -C "$DIR/render" checkout --quiet --detach "$COMMIT"
[ "$(git -C "$DIR/render" rev-parse HEAD)" = "$COMMIT" ] || { echo "render is not at $COMMIT" >&2; exit 1; }
[ -z "$(git -C "$DIR/render" status --porcelain)" ] || { echo "render has local changes" >&2; exit 1; }

# The modules the clients need (render-app and render-ws-java-client), tests skipped as in render's own Dockerfile.
cd "$DIR/render"
apptainer exec --bind "$DIR" "$DIR/maven-temurin21.sif" \
    mvn --batch-mode -Dmaven.repo.local="$DIR/m2" -Dproject.build.sourceEncoding=UTF-8 -Dmaven.test.skip \
        --projects ".,render-app,render-ws-java-client" package
JAR=$(ls "$DIR"/render/render-ws-java-client/target/render-ws-java-client-*-standalone.jar)
# build output only: the clone itself stays as checked out
[ -z "$(git -C "$DIR/render" status --porcelain --untracked-files=no)" ] || { echo "the build changed tracked files" >&2; exit 1; }

cat > "$DIR/setup.json" <<EOF
{
 "render_commit": "$COMMIT",
 "server_image": "$SERVER_IMAGE",
 "build_image": "$BUILD_IMAGE",
 "client_jar": "$JAR",
 "client_jar_sha256": "$(sha256sum "$JAR" | cut -d' ' -f1)",
 "java": "$(apptainer exec "$DIR/render-ws-with-mongodb.sif" bash -c 'ls -d /var/www/render/deploy/*jdk*' 2>/dev/null)",
 "date": "$(date -Iseconds)"
}
EOF
cat "$DIR/setup.json"
