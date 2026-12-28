#!/usr/bin/env bash
# Renders every built-in sound in sounds/ from ffmpeg synthesis alone: no
# samples, recordings or AI generation, so the results are dedicated CC0.
# After a change, update the hashes in sounds/LICENSES.md.
set -euo pipefail
OUT="${1:-$(cd "$(dirname "$0")/.." && pwd)/sounds}"
mkdir -p "$OUT/sfx"

# render <file> <seconds> <rate> <channels> <expression> [filters]
render() {
  local codec=(-codec:a libmp3lame -b:a 128k)
  [[ $1 == *.wav ]] && codec=(-codec:a pcm_s16le)
  ffmpeg -hide_banner -loglevel error -y -f lavfi -i "aevalsrc='$5':d=$2:s=$3" \
    -af "${6:-anull}" -ac "$4" -map_metadata -1 -fflags +bitexact -flags:a +bitexact \
    "${codec[@]}" "$OUT/$1"
}

# Whole-Hz partials and whole-second swells, so both loops join without a click.
# Studio bed: low open chord.
render bed.mp3 71 44100 2 \
  '0.22*sin(2*PI*110*t)+0.16*sin(2*PI*165*t)*(0.6+0.4*sin(2*PI*t*5/71))+0.12*sin(2*PI*220*t)*(0.6+0.4*sin(2*PI*t*3/71))+0.07*sin(2*PI*330*t)*(0.5+0.5*sin(2*PI*t*7/71))' 'volume=3dB'
# Dead-air loop: a slow major chord, clearly audible so silence detection stays quiet.
render emergency.mp3 30 44100 2 \
  '0.20*sin(2*PI*220*t)*(0.75+0.25*sin(2*PI*t/10))+0.16*sin(2*PI*277*t)*(0.75+0.25*sin(2*PI*t/6))+0.14*sin(2*PI*330*t)*(0.75+0.25*sin(2*PI*t/15))+0.08*sin(2*PI*440*t)*(0.5+0.5*sin(2*PI*t/5))' 'volume=3dB'
# Station ident: a wordless four-note rising chime.
render station_ident_default.wav 3.2 44100 1 \
  '0.30*(sin(2*PI*440*t)*exp(-2*t)+gte(t,0.22)*sin(2*PI*554.37*t)*exp(-2*(t-0.22))+gte(t,0.44)*sin(2*PI*659.25*t)*exp(-2*(t-0.44))+gte(t,0.66)*sin(2*PI*880*t)*exp(-1.4*(t-0.66)))' \
  'afade=t=in:d=0.01,afade=t=out:st=2.6:d=0.6,volume=2.5dB'
# Voice lead-in: silence.
render leadin.wav 0.8 44100 1 '0'

render sfx/airhorn.mp3 1.5 44100 2 \
  '0.30*(mod(t*466,1)+mod(t*470,1)+mod(t*587,1)-1.5)*(lt(t,0.18)+between(t,0.26,0.44)+gte(t,0.52))' \
  'lowpass=f=4500,afade=t=in:d=0.01,afade=t=out:st=1.25:d=0.23,volume=9.5dB'
# Applause: many short random noise ticks.
render sfx/applause.mp3 2.5 44100 2 \
  '(random(0)*2-1)*(0.12+0.5*pow(random(1),12)+0.4*pow(abs(sin(2*PI*7.3*t)*sin(2*PI*11.7*t)),8))' \
  'highpass=f=700,lowpass=f=6000,afade=t=in:d=0.4,afade=t=out:st=1.3:d=1.2,volume=12dB,alimiter=limit=0.95:level=false'
# Drum roll: accelerating noise hits, then a cymbal.
render sfx/drum-roll.mp3 2.5 44100 2 \
  '(random(0)*2-1)*(lt(t,1.8)*(0.25+0.3*t)*exp(-30*mod(t,0.055))+gte(t,1.8)*0.9*exp(-5*(t-1.8)))' \
  'highpass=f=180,lowpass=f=8000,afade=t=out:st=2.2:d=0.3,volume=5dB'
render sfx/record-scratch.mp3 1.5 44100 2 \
  '(0.5*sin(2*PI*(700*t-120*cos(2*PI*4*t)))+0.35*(random(0)*2-1))*abs(sin(2*PI*4*t))*lt(t,0.75)' \
  'highpass=f=300,lowpass=f=5000,volume=5dB'
# Vinyl stop: a chord whose pitch runs down to nothing.
render sfx/vinyl-stop.mp3 1.8 44100 2 \
  '0.30*(sin(2*PI*220*(t-t*t/3.6))+sin(2*PI*330*(t-t*t/3.6))+sin(2*PI*440*(t-t*t/3.6)))' \
  'afade=t=in:d=0.01,afade=t=out:st=1.4:d=0.4,volume=2dB'
render sfx/whoosh.mp3 1.2 44100 2 \
  '(random(0)*2-1)*pow(sin(PI*t/1.2),3)' \
  'highpass=f=400,lowpass=f=3500,volume=5.5dB'
