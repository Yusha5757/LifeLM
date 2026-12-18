import {test} from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFileSync} from 'node:fs';
import {fetchVerified, validateCatalog} from '../src/browser/artifacts.mjs';

const catalog = JSON.parse(readFileSync(new URL('../../../release/browser-catalog.json', import.meta.url)));
const record = catalog.models.find(item => item.model_id === 'final' && item.precision === 'int4');
const bytes = readFileSync(new URL('../../../release' + record.manifest.url, import.meta.url));

test('all bundled manifests match the catalog and weights remain on immutable Hugging Face URLs', () => {
  assert.equal(validateCatalog(catalog).models.length, 68);
  const modified = structuredClone(catalog);
  modified.models[0].weights.url = modified.models[0].manifest.url;
  assert.throws(() => validateCatalog(modified), /Invalid catalog URL/);
  modified.models[0].weights.url = catalog.models[0].weights.url;
  modified.models[0].manifest.url = record.manifest.url;
  assert.throws(() => validateCatalog(modified), /Invalid catalog URL/);
  assert.equal(createHash('sha256').update(bytes).digest('hex'), record.manifest.sha256);
});

test('downloaded manifest rejects unsolicited local paths and cross-origin redirects', async () => {
  Object.defineProperty(globalThis, 'location', {
    configurable: true, value: new URL('https://preview.example')
  });
  const response = new Response(bytes);
  Object.defineProperty(response, 'url', {value: 'https://elsewhere.example/manifest.json'});
  await assert.rejects(fetchVerified(record.manifest, 2_000_000, {fetcher: async () => response}),
    /Unapproved artifact origin/);
  await assert.rejects(fetchVerified(record.manifest, 2_000_000, {
    allowManifest: true, fetcher: async () => response
  }), /Manifest redirected/);
  const verified = await fetchVerified(record.manifest, 2_000_000, {
    allowManifest: true, fetcher: async request => {
      assert.equal(request.url, 'https://preview.example' + record.manifest.url);
      return new Response(bytes);
    }
  });
  assert.equal(verified.size, bytes.length);
});
