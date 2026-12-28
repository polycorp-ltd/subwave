// A replaced bundled sound must reach a station that already installed the old
// one, without touching an operator's own audio.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, writeFileSync } from 'node:fs';

const STATE = process.env.STATE_DIR!;
const jingles = await import('../src/broadcast/jingles.js');
const sfx = await import('../src/broadcast/sfx.js');
const beds = await import('../src/broadcast/beds.js');
const { SOUNDS_DIR } = await import('../src/config.js');

const bundled = (f: string) => readFileSync(`${SOUNDS_DIR}/${f}`);
const installed = (f: string) => readFileSync(`${STATE}/${f}`);

test('boot replaces stale installed built-ins', async () => {
  await jingles.ensureDefaultIdent();
  await sfx.ensureDefaults();
  await beds.ensureDefaults();
  const files = [
    ['jingles/station_ident_default.wav', 'station_ident_default.wav'],
    ['sfx/airhorn.mp3', 'sfx/airhorn.mp3'],
    ['beds/ambient-room.mp3', 'bed.mp3'],
  ];
  for (const [copy] of files) writeFileSync(`${STATE}/${copy}`, 'old sound');

  await jingles.ensureDefaultIdent();
  await sfx.ensureDefaults();
  await beds.ensureDefaults();

  for (const [copy, source] of files) assert.ok(installed(copy).equals(bundled(source)), copy);
});
