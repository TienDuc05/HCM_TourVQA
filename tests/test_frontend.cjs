// Regression tests for request/photo races, using a small DOM and fetch fixture.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { test } = require('node:test');

class Element {
  constructor(tag = 'div', root = false) {
    this.tag = tag;
    this.root = root;
    this.parent = null;
    this.children = [];
    this.dataset = {};
    this.style = {};
    this.hidden = false;
    this.value = '';
    this.textContent = '';
    this.className = '';
    this.events = {};
    this.classList = {
      contains: (name) => this.className.split(' ').includes(name),
      add: (name) => { if (!this.classList.contains(name)) this.className += ` ${name}`; },
      remove: (name) => { this.className = this.className.split(' ').filter(x => x !== name).join(' '); },
    };
  }
  set innerHTML(value) { this.children.forEach(x => { x.parent = null; }); this.children = []; }
  get isConnected() { return this.root || Boolean(this.parent?.isConnected); }
  get firstElementChild() { return this.children[0] || null; }
  addEventListener(name, handler) { this.events[name] = handler; }
  append(...nodes) { for (const n of nodes) { n.remove(); n.parent = this; this.children.push(n); } }
  appendChild(node) { this.append(node); }
  prepend(node) { node.remove(); node.parent = this; this.children.unshift(node); }
  remove() {
    if (this.parent) this.parent.children = this.parent.children.filter(x => x !== this);
    this.parent = null;
  }
  querySelector(selector) {
    for (const n of this.children) {
      if (n.classList.contains(selector.slice(1))) return n;
      const child = n.querySelector(selector);
      if (child) return child;
    }
    return null;
  }
  closest(selector) {
    return this.classList.contains(selector.slice(1)) ? this : this.parent?.closest(selector) || null;
  }
  focus() {}
  scrollIntoView() {}
}

// V5.39: giao diện ở thư mục web/.
const APP_JS = fs.readFileSync(path.join(__dirname, '../web/app.js'), 'utf8');

function harness(handler, extra = {}) {
  const elements = new Map();
  const timers = new Map();
  const revoked = [];
  const posts = [];
  let timerId = 0, urlId = 0;
  const context = vm.createContext({
    ...extra,
    document: {
      getElementById(id) {
        if (!elements.has(id)) elements.set(id, new Element('div', true));
        return elements.get(id);
      },
      createElement: tag => new Element(tag),
    },
    AbortController,
    FormData: class {
      constructor() { this.entries = new Map(); }
      append(key, value) { this.entries.set(key, value); }
      get(key) { return this.entries.get(key); }
    },
    URL: {
      createObjectURL: () => `blob:${++urlId}`,
      revokeObjectURL: url => revoked.push(url),
    },
    setTimeout: fn => { timers.set(++timerId, fn); return timerId; },
    clearTimeout: id => timers.delete(id),
    fetch: (url, options) => {
      if (url === '/api/health') return Promise.resolve({ json: async () => ({ status: 'ok' }) });
      posts.push({ url, options });
      return handler ? handler(url, options) : Promise.resolve({ ok: true, json: async () => ({ known: true, landmark: 'A', answer: 'OK' }) });
    },
  });
  vm.runInContext(APP_JS, context);
  return { context, elements, timers, revoked, posts, run: code => vm.runInContext(code, context) };
}

const photo = name => ({ name, type: 'image/jpeg', size: 10 });
function deferred() {
  let resolve;
  const promise = new Promise(r => { resolve = r; });
  return { promise, resolve };
}

test('an old suggestion keeps its own original question after a later question', async () => {
  const h = harness();
  h.context.file = photo('a.jpg');
  await h.run('handleFile(file)');
  h.run(`var oldItem = newItem('Question one'); oldItem.dataset.originalQuestion = 'Question one';
    render({ known: false, top3: [{ landmark: 'Place A' }] }, oldItem);`);
  const oldButton = h.run("oldItem.querySelector('.chip-suggest')");
  await h.run("ask('Question two')");
  await oldButton.events.click({ target: oldButton });
  assert.equal(h.posts.at(-1).options.body.get('question'), 'Place A — Question one');
});

test('changing photo aborts the old request without releasing a newer request', async () => {
  const responses = [];
  const h = harness((url, options) => {
    const pending = deferred();
    responses.push(pending);
    return new Promise((resolve, reject) => {
      pending.promise.then(resolve);
      options.signal.addEventListener('abort', () => reject(new Error('aborted')));
    });
  });
  h.context.file = photo('a.jpg');
  await h.run('handleFile(file)');
  const first = h.run("ask('Question one')");
  h.context.file = photo('b.jpg');
  await h.run('handleFile(file)');
  const second = h.run("ask('Question two')");
  await first;
  assert.equal(h.posts[0].options.signal.aborted, true);
  assert.equal(h.run('busy'), true);
  assert.equal(h.elements.get('askBtn').disabled, true);
  responses[1].resolve({ ok: true, json: async () => ({ known: true, landmark: 'B', answer: 'OK' }) });
  await second;
  assert.equal(h.run('busy'), false);
  assert.deepEqual(h.revoked, ['blob:1']);
});

test('a slow large-image conversion cannot replace a later selected image', async () => {
  const h = harness();
  const conversion = deferred();
  h.context.testShrink = () => conversion.promise;
  h.run('shrink = testShrink');
  h.context.largeFile = { ...photo('a.jpg'), size: 9 * 1024 * 1024 };
  const first = h.run('handleFile(largeFile)');
  h.context.smallFile = photo('b.jpg');
  await h.run('handleFile(smallFile)');
  conversion.resolve(photo('converted-a.jpg'));
  await first;
  assert.equal(h.run('photo.name'), 'b.jpg');
  assert.equal(h.run('photoSeq'), 1);
});

test('a page opened from disk calls the AI server address and remembers a new one', async () => {
  const urls = [];
  const store = new Map();
  const h = harness((url) => {
    urls.push(url);
    return Promise.resolve({ ok: true, json: async () => ({ known: true, landmark: 'A', answer: 'OK' }) });
  }, {
    location: { protocol: 'file:' },
    localStorage: { getItem: k => store.get(k) ?? null, setItem: (k, v) => store.set(k, v) },
  });
  assert.equal(h.elements.get('serverBar').hidden, false);
  assert.equal(h.elements.get('serverInput').value, 'http://127.0.0.1:5000');
  assert.equal(urls[0], 'http://127.0.0.1:5000/api/health');
  h.context.file = photo('a.jpg');
  await h.run('handleFile(file)');
  await h.run("ask('Đây là đâu?')");
  assert.equal(urls.at(-1), 'http://127.0.0.1:5000/api/answer');
  h.elements.get('serverInput').value = '192.168.1.5:5000/';
  h.elements.get('serverBtn').events.click();
  assert.equal(store.get('tourvqa.server'), 'http://192.168.1.5:5000');
  assert.equal(urls.at(-1), 'http://192.168.1.5:5000/api/health');
});

test('a timed-out request releases the button and reports a retryable error', async () => {
  const h = harness((url, options) => new Promise((resolve, reject) => {
    options.signal.addEventListener('abort', () => reject(new Error('aborted')));
  }));
  h.context.file = photo('a.jpg');
  await h.run('handleFile(file)');
  h.elements.get('question').value = 'Question';
  const request = h.run("ask('Question')");
  const timeout = [...h.timers.values()][0];
  timeout();
  await request;
  assert.equal(h.run('busy'), false);
  assert.equal(h.elements.get('askBtn').disabled, false);
  assert.match(h.elements.get('errorBox').textContent, /quá lâu/);
  assert.equal(h.timers.size, 0);
});
