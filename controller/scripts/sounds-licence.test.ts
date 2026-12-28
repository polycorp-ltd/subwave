// Every built-in sound can air on a public stream, so each must be recorded as
// CC0 in sounds/LICENSES.md, at the bytes that were checked.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readdirSync, readFileSync } from 'node:fs';

const SOUNDS = new URL('../../sounds/', import.meta.url);

test('every bundled sound is recorded as CC0 with its current hash', () => {
  const recorded = Object.fromEntries(
    [...readFileSync(new URL('LICENSES.md', SOUNDS), 'utf8')
      .matchAll(/^\| `([^`]+)` \|[^|]*\| CC0 \| `([0-9a-f]{64})` \|$/gm)]
      .map((m) => [m[1], m[2]]),
  );
  const shipped = Object.fromEntries(
    (readdirSync(SOUNDS, { recursive: true }) as string[])
      .filter((f) => /\.(mp3|wav|ogg|opus|flac|m4a|aac)$/i.test(f))
      .map((f) => [f, createHash('sha256').update(readFileSync(new URL(f, SOUNDS))).digest('hex')]),
  );
  assert.deepEqual(shipped, recorded);
});
