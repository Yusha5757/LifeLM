import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {test} from 'node:test';
import {DownloadError, fetchVerified} from '../src/browser/artifacts.mjs';

const url = 'https://huggingface.co/example/model/resolve/' + 'a'.repeat(40) + '/weights';
const contents = 'verified';
const record = {url, bytes: contents.length, sha256: createHash('sha256').update(contents).digest('hex')};
const good = () => new Response(contents);
const retrieve = options => fetchVerified(record, 100, {retryBaseMs: 0, ...options});

test('retries a rejected fetch and transient HTTP error before verifying the complete response', async () => {
 const retries = [];
 let requests = 0;
 const blob = await retrieve({
  onRetry: (...args) => retries.push(args),
  fetcher: async (request, options) => {
   assert.equal(request.credentials, 'omit');
   assert.equal(options.cache, 'no-store');
   if (++requests === 1) throw new TypeError('Network request failed');
   if (requests === 2) return new Response(null, {status: 503});
   return good();
  }
 });
 assert.equal(await blob.text(), contents);
 assert.deepEqual(retries, [[2, 3], [3, 3]]);
 assert.equal(requests, 3);
});

test('stops after three failures and preserves the last technical cause', async () => {
 const cause = new TypeError('Connection reset');
 let requests = 0;
 await assert.rejects(retrieve({fetcher: async () => { requests++; throw cause; }}),
  error => error instanceof DownloadError && error.cause === cause);
 assert.equal(requests, 3);
});

test('restarts only the failed stream from zero after partial bytes', async () => {
 const progress = [];
 let requests = 0;
 await retrieve({
  onProgress: bytes => progress.push(bytes),
  fetcher: async () => {
   if (++requests > 1) return good();
   let sent = false;
   return new Response(new ReadableStream({
    pull(controller) {
     if (sent) controller.error(new TypeError('Connection interrupted'));
     else {
      sent = true;
      controller.enqueue(new TextEncoder().encode('ver'));
     }
    }
   }));
  }
 });
 assert.deepEqual(progress, [0, 3, 0, contents.length]);
});

test('cancellation interrupts retry backoff immediately', async () => {
 const controller = new AbortController();
 let requests = 0;
 const start = performance.now();
 const blob = retrieve({
  signal: controller.signal, retryBaseMs: 5000,
  onRetry: () => setTimeout(() => controller.abort(), 5),
  fetcher: async () => { requests++; throw new TypeError('Offline'); }
 });
 await assert.rejects(blob, {name: 'AbortError'});
 assert.equal(requests, 1);
 assert.ok(performance.now() - start < 2000);
});

test('permanent HTTP failures and long rate-limit delays stop without retrying', async () => {
 for (const [status, headers] of [[404, {}], [429, {'Retry-After': '120'}]]) {
  let requests = 0;
  await assert.rejects(retrieve({fetcher: async () => {
   requests++;
   return new Response(null, {status, headers});
  }}), new RegExp(`HTTP ${status}`));
  assert.equal(requests, 1);
 }
});

test('an unapproved URL, a size mismatch or a hash mismatch is never retried', async () => {
 for (const [identity, response, message, calls] of [
  [{...record, url: url.replace('huggingface.co', 'elsewhere.example')}, good, /Unapproved artifact origin/, 0],
  [{...record, url: url.replace('a'.repeat(40), 'main')}, good, /Unapproved artifact origin/, 0],
  [record, () => new Response('short'), /size mismatch/, 1],
  [{...record, sha256: 'a'.repeat(64)}, good, /SHA-256 mismatch/, 1]
 ]) {
  let requests = 0;
  await assert.rejects(fetchVerified(identity, 100, {fetcher: async () => {
   requests++;
   return response();
  }}), message);
  assert.equal(requests, calls);
 }
});

test('cache lookup and quota write failures do not block verified bytes', async () => {
 const failures = [];
 const blob = await retrieve({
  cache: {
   async match() { throw new DOMException('Storage denied', 'SecurityError'); },
   async put() { throw new DOMException('Quota exceeded', 'QuotaExceededError'); }
  },
  fetcher: async () => good(),
  onCacheFailure: error => failures.push(error.name)
 });
 assert.equal(await blob.text(), contents);
 assert.deepEqual(failures, ['SecurityError', 'QuotaExceededError']);
});

test('a corrupt cache entry cannot pass verification when deletion fails', async () => {
 const failures = [];
 let downloads = 0;
 const blob = await retrieve({
  cache: {
   async match() { return new Response('corrupt!'); },
   async delete() { throw new DOMException('Storage denied', 'SecurityError'); },
   async put() {}
  },
  fetcher: async () => { downloads++; return good(); },
  onCacheFailure: error => failures.push(error.name)
 });
 assert.equal(await blob.text(), contents);
 assert.equal(downloads, 1);
 assert.deepEqual(failures, ['SecurityError']);
});

test('stopping does not wait for a stalled cache lookup', async () => {
 const controller = new AbortController();
 let lookupStarted;
 const started = new Promise(resolve => { lookupStarted = resolve; });
 const download = retrieve({
  signal: controller.signal,
  cache: {match() { lookupStarted(); return new Promise(() => {}); }},
  fetcher: async () => assert.fail('Download started after cancellation')
 });
 await started;
 controller.abort();
 await assert.rejects(download, {name: 'AbortError'});
});
