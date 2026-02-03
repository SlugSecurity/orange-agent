#!/usr/bin/env bash
set -euo pipefail

SPEAKER_NAME="BotSpeaker"
MIC_NAME="BotMic"
LOOPBACK_MEDIA="BotMonitor"

get_sink_module() {
	pactl list sinks 2>/dev/null | awk -v name="$1" '
		/^\tName: / { found = ($2 == name) }
		found && /Owner Module: / { print $NF; exit }
	'
}

get_loopback_module() {
	pactl list sink-inputs 2>/dev/null | awk -v media="$1" '
		/Owner Module: / { mod = $NF }
		$0 ~ "media.name = \"" media "\"" { print mod; exit }
	'
}

sink_exists() {
	[[ -n "$(get_sink_module "$1")" ]]
}

teardown() {
	echo "tearing down virtual audio devices..."

	local id

	id=$(get_loopback_module "$LOOPBACK_MEDIA")
	if [[ -n "$id" ]]; then
		pactl unload-module "$id"
		echo "  removed loopback"
	fi

	id=$(get_sink_module "$MIC_NAME")
	if [[ -n "$id" ]]; then
		pactl unload-module "$id"
		echo "  removed $MIC_NAME"
	fi

	id=$(get_sink_module "$SPEAKER_NAME")
	if [[ -n "$id" ]]; then
		pactl unload-module "$id"
		echo "  removed $SPEAKER_NAME"
	fi

	echo "done"
}

setup() {
	echo "setting up virtual audio devices..."

	if sink_exists "$SPEAKER_NAME"; then
		echo "  $SPEAKER_NAME already exists, skipping"
	else
		pactl load-module module-null-sink sink_name="$SPEAKER_NAME" \
			sink_properties=device.description="$SPEAKER_NAME" > /dev/null
		echo "  created $SPEAKER_NAME"
	fi

	if sink_exists "$MIC_NAME"; then
		echo "  $MIC_NAME already exists, skipping"
	else
		pactl load-module module-null-sink sink_name="$MIC_NAME" \
			sink_properties=device.description="$MIC_NAME" > /dev/null
		echo "  created $MIC_NAME"
	fi

	if [[ -n "$(get_loopback_module "$LOOPBACK_MEDIA")" ]]; then
		echo "  loopback already exists, skipping"
	else
		pactl load-module module-loopback \
			source="${SPEAKER_NAME}.monitor" \
			sink_input_properties=media.name="$LOOPBACK_MEDIA" > /dev/null
		echo "  created loopback (${SPEAKER_NAME}.monitor -> default speakers)"
	fi

	echo ""
	echo "done. discord settings:"
	echo "  output device: $SPEAKER_NAME"
	echo "  input device:  Monitor of $MIC_NAME"
}

if [[ "${1:-}" == "--teardown" ]]; then
	teardown
else
	setup
fi
