const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const base = path.join(__dirname, '../app/static');
const examples = JSON.parse(fs.readFileSync(path.join(base, 'examples.json'), 'utf8'));
async function page(response = {ok: true, status: 200, data: {output: '{}', validation: {valid: true, errors: []}, attempts: [{}], latency_seconds: 1, tokens_per_second: 3}}) {
  class Element {
    constructor() { this.value = ''; this.textContent = ''; this.hidden = false; this.disabled = false; this.checked = false; this.dataset = {}; this.events = {}; this.classList = {toggle() {}}; }
    addEventListener(name, fn) { this.events[name] = fn; }
    setAttribute() {}
    append() {}
    remove() {}
    click() { return this.events.click?.({preventDefault() {}}); }
  }
  const html = fs.readFileSync(path.join(base, 'index.html'), 'utf8');
  const elements = Object.fromEntries([...html.matchAll(/id="([^"]+)"/g)].map(m => [m[1], new Element()]));
  elements.tokens.value = '512'; elements.repair.value = '0';
  const tabs = ['json', 'sql', 'tool'].map(task => { const e = new Element(); e.dataset.task = task; return e; });
  const calls = [];
  const document = {getElementById: id => elements[id], querySelector: () => new Element(), querySelectorAll: selector => selector === '.task-tab' ? tabs : [...tabs, ...['input-text', 'context', 'tokens', 'repair', 'constrained', 'generate', 'example', 'preview'].map(id => elements[id])], createElement: () => new Element(), body: new Element()};
  const fetch = async (url, options) => {
    calls.push({url, options});
    if (url === '/health') return {ok: true, json: async () => ({model_loaded: false})};
    if (url.endsWith('examples.json')) return {ok: true, json: async () => examples};
    return {ok: response.ok, status: response.status, json: async () => response.data};
  };
  vm.runInNewContext(fs.readFileSync(path.join(base, 'app.js'), 'utf8'), {document, fetch, navigator: {clipboard: {writeText: async () => {}}}, setInterval: () => 1, clearInterval() {}, setTimeout: fn => fn(), console});
  await new Promise(resolve => setImmediate(resolve));
  return {elements, tabs, calls, submit: () => elements.form.events.submit({preventDefault() {}})};
}
test('sample is labeled and never calls model', async () => {
  const p = await page(); p.elements.preview.click();
  assert.equal(p.elements['result-badge'].textContent, 'Đáp án mẫu');
  assert.match(p.elements['result-note'].textContent, /không phải kết quả model/);
  assert.equal(p.elements.latency.textContent, '—');
  assert.equal(p.calls.filter(c => c.url === '/generate').length, 0);
});
test('invalid JSON is caught before generation', async () => {
  const p = await page(); p.elements.context.value = '{broken'; await p.submit();
  assert.match(p.elements['request-error'].textContent, /JSON đầu vào không hợp lệ/);
  assert.equal(p.calls.filter(c => c.url === '/generate').length, 0);
});
test('SQL switch disables constraints and sends database schema', async () => {
  const p = await page(); p.elements.constrained.checked = true; p.tabs[1].click();
  assert.equal(p.elements.constrained.disabled, true); await p.submit();
  const payload = JSON.parse(p.calls.find(c => c.url === '/generate').options.body);
  assert.equal(payload.task, 'sql'); assert.equal(payload.constrained, false);
  assert.match(payload.database_schema, /CREATE TABLE/);
});
test('tool request preserves schemas', async () => {
  const p = await page(); p.tabs[2].click(); await p.submit();
  const payload = JSON.parse(p.calls.find(c => c.url === '/generate').options.body);
  assert.deepEqual(payload.tools, examples.tool.request.tools);
});
test('model failure is visible and unlocks form', async () => {
  const p = await page({ok: false, status: 503, data: {detail: 'CUDA unavailable'}}); await p.submit();
  assert.match(p.elements['request-error'].textContent, /CUDA unavailable/);
  assert.equal(p.elements.generate.disabled, false);
  assert.equal(p.elements['result-badge'].textContent, 'Không hoàn thành');
});
