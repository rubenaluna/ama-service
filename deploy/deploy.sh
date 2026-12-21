#!/usr/bin/env bash
# Deploys ONE service on the shared box. The service's workflow ships this file
# to the instance over SSM and runs it there, as root:
#
#   deploy.sh deploy <image-uri>   start the new version, check it, switch traffic, retire the old one
#   deploy.sh rollback             go back to the previous version (run it again to go forward)
#
# Edit only the block below. Everything under it is the same in every service.
set -euo pipefail

# ---- what this service is --------------------------------------------------
NAME=ama-service
DOMAIN=ama.rubenluna.com
PORT=8000
HEALTH=/health
ENV=(
  "PORT=8000"
  "CONTEXT_S3_URI=s3://rubenluna/ruben.txt"
  "ALLOWED_ORIGINS=https://rubenluna.com,https://www.rubenluna.com,http://localhost:5173,https://dev.rubenluna.com"
)
SECRETS=(
  "ANTHROPIC_API_KEY=app/anthropic-api-key"
)
# ----------------------------------------------------------------------------

REGION=${AWS_REGION:-us-east-2}
DIR=/opt/services/$NAME
SITE=/opt/caddy/sites/$NAME.caddy
mkdir -p "$DIR" /opt/caddy/sites
exec 9>/opt/services/.lock
flock -w 600 9

current() { cat "$DIR/current" 2>/dev/null || true; }
others()  { docker ps -a --filter "label=deploy.service=$NAME" --format '{{.Names}}' | grep -vxF "${1:-}" | sort -r || true; }

wait_healthy() { # container
  local ip
  for _ in $(seq 1 30); do
    ip=$(docker inspect -f '{{(index .NetworkSettings.Networks "web").IPAddress}}' "$1" 2>/dev/null || true)
    if [ -n "$ip" ] && curl -fs -o /dev/null --max-time 3 "http://$ip:$PORT$HEALTH"; then return 0; fi
    [ "$(docker inspect -f '{{.State.Running}}' "$1" 2>/dev/null)" = true ] || return 1
    sleep 2
  done
  return 1
}

# Point Caddy at <container>. If Caddy rejects the config, put the old one back.
switch_to() { # container
  local old="" out
  [ -f "$SITE" ] && old=$(cat "$SITE")
  cat >"$SITE" <<SITE_EOF
$DOMAIN {
	reverse_proxy $1:$PORT {
		health_uri $HEALTH
		stream_close_delay 30s
	}
}
SITE_EOF
  if out=$(docker exec caddy caddy validate --config /etc/caddy/Caddyfile 2>&1 \
        && docker exec caddy caddy reload --config /etc/caddy/Caddyfile 2>&1); then
    printf '%s' "$1" >"$DIR/current"
    return 0
  fi
  echo "caddy rejected the config:" >&2; echo "$out" >&2
  if [ -n "$old" ]; then printf '%s\n' "$old" >"$SITE"; else rm -f "$SITE"; fi
  docker exec caddy caddy reload --config /etc/caddy/Caddyfile >/dev/null 2>&1 || true
  return 1
}

case ${1:-} in
deploy)
  image=${2:?usage: deploy.sh deploy <image-uri>}
  [[ $image =~ ^[A-Za-z0-9._/:@-]+$ ]] || { echo "bad image: $image" >&2; exit 2; }
  prev=$(current)

  echo "==> $NAME: pulling $image"
  aws ecr get-login-password --region "$REGION" | docker login --username AWS --password-stdin "${image%%/*}" >/dev/null
  docker pull -q "$image" >/dev/null

  echo "==> $NAME: preparing environment"
  envfile="$DIR/env"; tmp=$(mktemp "$DIR/.env.XXXXXX"); trap 'rm -f "$tmp"' EXIT
  chmod 600 "$tmp"
  for kv in "${ENV[@]}"; do printf '%s\n' "$kv" >>"$tmp"; done
  for kv in "${SECRETS[@]}"; do
    value=$(aws secretsmanager get-secret-value --region "$REGION" --secret-id "${kv#*=}" --query SecretString --output text) \
      || { echo "cannot read secret ${kv#*=}" >&2; exit 1; }
    printf '%s=%s\n' "${kv%%=*}" "$value" >>"$tmp"
  done
  mv "$tmp" "$envfile"; trap - EXIT

  new="$NAME-$(date +%Y%m%d%H%M%S)"
  echo "==> $NAME: starting $new"
  docker run -d --name "$new" --network web --restart unless-stopped --env-file "$envfile" \
    --label "deploy.service=$NAME" --label "deploy.image=$image" "$image" >/dev/null
  discard() { docker logs --tail 50 "$new" >&2 || true; docker rm -f "$new" >/dev/null 2>&1 || true; }

  echo "==> $NAME: waiting for $HEALTH"
  wait_healthy "$new" || { echo "not healthy; ${prev:-nothing} stays live" >&2; discard; exit 1; }
  echo "==> $NAME: switching traffic"
  switch_to "$new" || { echo "${prev:-nothing} stays live" >&2; discard; exit 1; }

  [ -z "$prev" ] || { echo "==> $NAME: retiring $prev"; docker stop -t 30 "$prev" >/dev/null 2>&1 || true; }
  # Keep only the live one and the one before it (stopped) for rollback.
  for old in $(others "$new"); do [ "$old" = "$prev" ] || docker rm -f "$old" >/dev/null 2>&1 || true; done
  echo "==> $NAME: live at https://$DOMAIN ($new)"
  ;;

rollback)
  cur=$(current); [ -n "$cur" ] || { echo "$NAME has no live version" >&2; exit 1; }
  target=$(others "$cur" | head -n1)
  [ -n "$target" ] || { echo "no previous version of $NAME to go back to" >&2; exit 1; }
  echo "==> $NAME: rolling back $cur -> $target"
  was=$(docker inspect -f '{{.State.Running}}' "$target")
  [ "$was" = true ] || docker start "$target" >/dev/null
  undo() { [ "$was" = true ] || docker stop -t 10 "$target" >/dev/null 2>&1 || true; }
  wait_healthy "$target" || { echo "$target is not healthy; $cur stays live" >&2; undo; exit 1; }
  switch_to "$target" || { echo "$cur stays live" >&2; undo; exit 1; }
  docker stop -t 30 "$cur" >/dev/null 2>&1 || true
  echo "==> $NAME: live at https://$DOMAIN ($target); run rollback again to go forward"
  ;;

*) echo "usage: deploy.sh deploy <image-uri> | rollback" >&2; exit 2 ;;
esac
