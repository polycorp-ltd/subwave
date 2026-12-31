// `preview: true` on /dj/say hands the line back and puts nothing on air: it
// neither announces nor counts as an operator press. Without it the request
// reaches the airing route. Run: `npm test -- dj-say-preview`.
import assert from 'node:assert/strict';
import test, { mock } from 'node:test';
import express from 'express';
import type { AddressInfo } from 'node:net';

process.env.ADMIN_USER = 'admin';
process.env.ADMIN_PASS = 'preview-test-pass';

const { router } = await import('../src/routes/dj.js');
const { queue } = await import('../src/broadcast/queue.js');

test('a preview returns the words without airing them', async (t) => {
  const announce = mock.method(queue, 'announce', async () => ({ ok: true }) as any);
  const pressed = mock.method(queue, 'noteOperatorOnAir', () => {});
  const app = express().use(express.json()).use(router);
  const server = app.listen(0, '127.0.0.1');
  await new Promise((r) => server.once('listening', r));
  t.after(() => { server.close(); mock.restoreAll(); });
  const say = (body: object) => fetch(`http://127.0.0.1:${(server.address() as AddressInfo).port}/dj/say`, {
    method: 'POST',
    headers: {
      'content-type': 'application/json',
      authorization: `Basic ${Buffer.from('admin:preview-test-pass').toString('base64')}`,
    },
    body: JSON.stringify(body),
  });

  const res = await say({ text: ' Last orders at eleven. ', mode: 'raw', preview: true });
  assert.equal(res.status, 200);
  assert.deepEqual(await res.json(), {
    ok: true, mode: 'raw', kind: 'dj-speak', spoken: 'Last orders at eleven.', preview: true,
  });
  assert.equal((await say({ text: '  ', preview: true })).status, 400);
  assert.equal(announce.mock.callCount(), 0);
  assert.equal(pressed.mock.callCount(), 0);

  assert.equal((await say({ text: 'Last orders.', mode: 'raw' })).status, 200);
  assert.equal(announce.mock.callCount(), 1);
  assert.equal(pressed.mock.callCount(), 1);
});
