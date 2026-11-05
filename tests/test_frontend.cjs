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
  set textContent(value) {
    this._textContent = String(value);
    this.children.forEach(x => { x.parent = null; });
    this.children = [];
  }
  get textContent() { return this._textContent + this.children.map(x => x.textContent).join(''); }
  set innerHTML(value) { this.textContent = ''; }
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
  setAttribute(name, value) { this[name] = String(value); }
  removeAttribute(name) { delete this[name]; }
}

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
  const archived = h.elements.get('qaHistoryList').children[0];
  assert.equal(archived.tag, 'details');
  assert.equal(archived.querySelector('.qa-item'), h.run('oldItem'));
  assert.equal(archived.querySelector('.chip-suggest'), oldButton);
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

function sampleHarness(extra = {}) {
  const urls = [];
  const h = harness((url) => {
    urls.push(url);
    if (url.endsWith('.jpg')) return Promise.resolve({ ok: true, blob: async () => ({ type: 'image/jpeg', size: 10 }) });
    return Promise.resolve({ ok: true, json: async () => ({ known: true, landmark: 'Chợ Bến Thành', answer: 'OK' }) });
  }, { File: class { constructor(parts, name, opts) { this.name = name; this.type = opts.type; this.size = 10; } }, ...extra });
  const card = new Element('button');
  card.className = 'sample';
  card.dataset.src = 'samples/chobenthanh.jpg';
  h.elements.get('samplesLeft').append(card);
  return { h, urls, card };
}

test('a sample photo is loaded but not asked about until the user asks', async () => {
  const { h, urls, card } = sampleHarness();
  await h.elements.get('samplesLeft').events.click({ target: card });
  assert.equal(urls.find(u => u.endsWith('.jpg')), 'samples/chobenthanh.jpg');
  assert.equal(urls.some(u => u.includes('/api/answer')), false);
  assert.equal(h.run('questionInput.value'), '');
  assert.equal(h.run('photo.name'), 'chobenthanh.jpg');
  assert.equal(card.classList.contains('active'), true);
  const right = new Element('button');
  right.className = 'sample';
  right.dataset.src = 'samples/landmark81.jpg';
  h.elements.get('samplesRight').append(right);
  await h.elements.get('samplesRight').events.click({ target: right });
  assert.equal(h.run('photo.name'), 'landmark81.jpg');
  assert.equal(card.classList.contains('active'), false);
  assert.equal(right.classList.contains('active'), true);
  h.context.file = photo('mine.jpg');
  await h.run('handleFile(file)');
  assert.equal(right.classList.contains('active'), false);
});

test('the example photo in the empty result panel fills the question but waits for the user to ask', async () => {
  const { h, urls } = sampleHarness();
  const tryBtn = h.elements.get('trySample');
  tryBtn.dataset.src = 'samples/landmark81.jpg';
  tryBtn.dataset.question = 'Toà nhà có bao nhiêu tầng?';
  await tryBtn.events.click();
  assert.equal(h.run('photo.name'), 'landmark81.jpg');
  assert.equal(h.run('questionInput.value'), 'Toà nhà có bao nhiêu tầng?');
  assert.equal(h.elements.get('askBtn').disabled, false);
  assert.equal(urls.some(u => u.includes('/api/answer')), false);
});

test('a page opened from disk loads sample photos from the AI server', async () => {
  const { h, urls, card } = sampleHarness({
    location: { protocol: 'file:' },
    localStorage: { getItem: () => null, setItem: () => {} },
  });
  await h.elements.get('samplesLeft').events.click({ target: card });
  assert.equal(urls.find(u => u.endsWith('.jpg')), 'http://127.0.0.1:5000/samples/chobenthanh.jpg');
  assert.equal(urls.some(u => u.includes('/api/answer')), false);
});

test('a slow sample cannot replace a newer uploaded photo', async () => {
  const pending = deferred();
  const { h, card } = sampleHarness();
  h.context.fetchSample = () => pending.promise;
  h.run('fetch = fetchSample');
  const sample = h.elements.get('samplesLeft').events.click({ target: card });
  h.context.file = photo('my-photo.jpg');
  await h.run('handleFile(file)');
  pending.resolve({ ok: true, blob: async () => ({ type: 'image/jpeg', size: 10 }) });
  await sample;
  assert.equal(h.run('photo.name'), 'my-photo.jpg');
  assert.equal(card.classList.contains('active'), false);
  assert.equal(h.elements.get('photoName').textContent, 'my-photo.jpg');
});

test('sample selection follows the last click even when the earlier download finishes later', async () => {
  const first = deferred(), second = deferred();
  const { h } = sampleHarness();
  h.context.fetchSample = url => url.includes('chobenthanh') ? first.promise : second.promise;
  h.run('fetch = fetchSample');
  const a = h.run("useSample('samples/chobenthanh.jpg')");
  const b = h.run("useSample('samples/landmark81.jpg')");
  second.resolve({ ok: true, blob: async () => ({ type: 'image/jpeg', size: 10 }) });
  await b;
  first.resolve({ ok: true, blob: async () => ({ type: 'image/jpeg', size: 10 }) });
  await a;
  assert.equal(h.run('photo.name'), 'landmark81.jpg');
  assert.equal(h.run('preparingPhoto'), false);
});

test('preparing a replacement photo prevents sending the previously selected image', async () => {
  const conversion = deferred();
  const h = harness();
  h.context.file = photo('old.jpg');
  await h.run('handleFile(file)');
  h.elements.get('question').value = 'Đây là đâu?';
  h.context.testShrink = () => conversion.promise;
  h.run('shrink = testShrink');
  h.context.largeFile = { ...photo('new.jpg'), size: 9 * 1024 * 1024 };
  const selection = h.run('handleFile(largeFile)');
  assert.equal(h.elements.get('askBtn').disabled, true);
  await h.run("ask('Đây là đâu?')");
  assert.equal(h.posts.length, 0);
  conversion.resolve(photo('new.jpg'));
  await selection;
  assert.equal(h.elements.get('askBtn').disabled, false);
  await h.run("ask('Đây là đâu?')");
  assert.equal(h.posts.at(-1).options.body.get('image').name, 'new.jpg');
});

test('removing a photo aborts its request and clears the preview and results', async () => {
  const h = harness((url, options) => new Promise((resolve, reject) => {
    options.signal.addEventListener('abort', () => reject(new Error('aborted')));
  }));
  h.context.file = photo('a.jpg');
  await h.run('handleFile(file)');
  const request = h.run("ask('Đây là đâu?')");
  h.elements.get('clearPhotoBtn').events.click();
  await request;
  assert.equal(h.run('photo'), null);
  assert.equal(h.run('photoId'), null);
  assert.equal(h.run('busy'), false);
  assert.equal(h.elements.get('previewImg').src, undefined);
  assert.equal(h.elements.get('photoName').textContent, '');
  assert.equal(h.elements.get('clearPhotoBtn').hidden, true);
  assert.equal(h.elements.get('qaLog').children.length, 0);
  assert.equal(h.elements.get('askBtn').disabled, true);
  assert.deepEqual(h.revoked, ['blob:1']);
});

test('Enter does not send a question while a Vietnamese input method is composing', async () => {
  const h = harness();
  h.context.file = photo('a.jpg');
  await h.run('handleFile(file)');
  let sent = false, prevented = false;
  h.elements.get('askBtn').click = () => { sent = true; };
  h.elements.get('question').events.keydown({
    key: 'Enter', isComposing: true, shiftKey: false,
    preventDefault() { prevented = true; },
  });
  assert.equal(sent, false);
  assert.equal(prevented, false);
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

const flush = async (n = 5) => { for (let i = 0; i < n; i++) await new Promise(r => setImmediate(r)); };

test('a follow-up question sends only the image id, and resends the photo if the server dropped it', async () => {
  const replies = [
    { ok: true, status: 200, json: async () => ({ known: true, landmark: 'A', answer: 'OK', image_id: 'abc' }) },
    { ok: true, status: 200, json: async () => ({ known: true, landmark: 'A', answer: 'OK 2' }) },
    { ok: false, status: 410, json: async () => ({ error: 'gone', code: 'image_expired' }) },
    { ok: true, status: 200, json: async () => ({ known: true, landmark: 'A', answer: 'OK 3', image_id: 'def' }) },
  ];
  const h = harness(() => Promise.resolve(replies.shift()));
  h.context.file = photo('a.jpg');
  await h.run('handleFile(file)');
  await h.run("ask('Q1')");
  await h.run("ask('Q2')");
  await h.run("ask('Q3')");
  const sent = h.posts.map(p => p.options.body);
  assert.equal(sent[0].get('image').name, 'a.jpg');
  assert.equal(sent[1].get('image'), undefined);
  assert.equal(sent[1].get('image_id'), 'abc');
  assert.equal(sent[2].get('image_id'), 'abc');
  assert.equal(sent[3].get('image').name, 'a.jpg');
  assert.equal(h.run('photoId'), 'def');
  assert.equal(h.elements.get('errorBox').hidden, true);
  h.context.file = photo('b.jpg');
  await h.run('handleFile(file)');
  assert.equal(h.run('photoId'), null);
});

test('long answers are split into sentences with prices and opening hours in bold', () => {
  const h = harness();
  h.context.el = new Element('p');
  h.run(`fillAnswer(el, "Theo trang chính thức của Dinh Độc Lập (TP. Hồ Chí Minh): vé 40.000đ/người lớn. "
    + "Combo Dinh + khu trưng bày: 80.000đ người lớn, 20.000đ trẻ em. Mở cửa 8h00 – 16h30 hằng ngày, có 5 đường vào.")`);
  const parts = h.context.el.children;
  assert.deepEqual(parts.filter(c => c.tag === 'b').map(c => c.textContent), ['40.000đ', '80.000đ', '20.000đ', '8h00 – 16h30']);
  assert.equal(parts.map(c => c.textContent).join('').split('\n').length, 3);
  h.context.el = new Element('p');
  h.run('fillAnswer(el, "Đây là Chợ Bến Thành. Quận 1.")');
  assert.equal(h.context.el.children.map(c => c.textContent).join(''), 'Đây là Chợ Bến Thành. Quận 1.');
});

test('a shrunk photo keeps the original EXIF (GPS) with the rotation tag reset', () => {
  const h = harness();
  const tiff = [0x49, 0x49, 0x2A, 0x00, 0x08, 0, 0, 0, 0x02, 0x00,
    0x12, 0x01, 0x03, 0x00, 0x01, 0, 0, 0, 0x06, 0x00, 0, 0,
    0x25, 0x88, 0x04, 0x00, 0x01, 0, 0, 0, 0x26, 0, 0, 0,
    0, 0, 0, 0];
  const payload = [0x45, 0x78, 0x69, 0x66, 0, 0, ...tiff];
  const len = payload.length + 2;
  const jpeg = new Uint8Array([0xFF, 0xD8, 0xFF, 0xE1, len >> 8, len & 255, ...payload, 0xFF, 0xDA, 0, 2]);
  h.context.buf = jpeg.buffer;
  const seg = h.run('exifSegment(buf)');
  assert.equal(seg.length, len + 2);
  const v = new DataView(seg.buffer);
  assert.equal(v.getUint16(28, true), 1);
  assert.equal(v.getUint16(32, true), 0x8825);
  assert.equal(jpeg[6 + 6 + 18], 6);
  h.context.buf = new Uint8Array([0xFF, 0xD8, 0xFF, 0xDA, 0, 2]).buffer;
  assert.equal(h.run('exifSegment(buf)'), null);
});

test('the feedback form sends the chosen answer and the comment, never the photo', async () => {
  const h = harness();
  h.elements.get('feedbackForm').hidden = true;
  h.elements.get('feedbackToggle').events.click();
  assert.equal(h.elements.get('feedbackForm').hidden, false);
  assert.equal(h.elements.get('feedbackToggle')['aria-expanded'], 'true');
  h.elements.get('feedbackText').value = 'Góp ý chung';
  h.elements.get('feedbackForm').events.submit({ preventDefault() {} });
  await flush();
  assert.equal(h.posts.at(-1).url, '/api/feedback');
  assert.equal(h.posts.at(-1).options.body.get('comment'), 'Góp ý chung');
  assert.equal(h.posts.at(-1).options.body.get('question'), undefined);
  h.context.file = photo('a.jpg');
  await h.run('handleFile(file)');
  await h.run("ask('Q1')");
  await h.run("ask('Q2')");
  const select = h.elements.get('feedbackQ');
  assert.deepEqual(select.children.map(o => o.textContent), ['Q2', 'Q1']);
  assert.equal(select.value, '1');
  select.value = '0';
  h.elements.get('feedbackText').value = ' Sai giá vé ';
  h.elements.get('feedbackForm').events.submit({ preventDefault() {} });
  await flush();
  const last = h.posts.at(-1);
  assert.equal(last.url, '/api/feedback');
  assert.equal(last.options.body.get('question'), 'Q1');
  assert.equal(last.options.body.get('answer'), 'OK');
  assert.equal(last.options.body.get('comment'), 'Sai giá vé');
  assert.equal(last.options.body.get('image'), undefined);
  assert.equal(last.options.body.get('image_id'), undefined);
  assert.match(h.elements.get('feedbackStatus').textContent, /cảm ơn/);
  h.context.file = photo('b.jpg');
  await h.run('handleFile(file)');
  assert.equal(select.children.length, 0);
});

test('the offline light turns itself off once the server answers again', async () => {
  let up = false;
  const h = harness((url) => (url.endsWith('/api/health')
    ? (up ? Promise.resolve({ json: async () => ({ status: 'ok' }) }) : Promise.reject(new TypeError('down')))
    : Promise.resolve({ ok: true, json: async () => ({}) })), {
    location: { protocol: 'file:' },
    localStorage: { getItem: () => null, setItem: () => {} },
  });
  await flush();
  assert.equal(h.elements.get('statusPill').hidden, false);
  assert.equal(h.timers.size, 1);
  up = true;
  [...h.timers.values()][0]();
  await flush();
  assert.equal(h.elements.get('statusPill').hidden, true);
  assert.equal(h.timers.size, 0);
});

test('a recognised place gets a card; unsure ticket or hours become buttons that ask', async () => {
  const card = { type: 'Di tích', district: 'Quận 1', summary: 'Giới thiệu.', maps_url: 'https://www.google.com/maps/search/?api=1&query=A',
    ticket: null, has_ticket_info: true, hours: '7:00–17:00', has_hours_info: true,
    nearby: [{ name: 'B', maps_url: 'javascript:alert(1)' }] };
  const h = harness(() => Promise.resolve({ ok: true, json: async () => ({ known: true, landmark: 'A', answer: 'OK', place_card: card }) }));
  h.context.file = photo('a.jpg');
  await h.run('handleFile(file)');
  await h.run("ask('Q')");
  const box = h.elements.get('placeCard');
  assert.equal(box.hidden, false);
  const facts = box.querySelector('.place-facts');
  const btn = facts.querySelector('.link-btn');
  assert.equal(btn.textContent, 'Xem chi tiết');
  assert.equal(facts.querySelector('.fact-value').textContent, '7:00–17:00');
  assert.equal(box.querySelector('.map-link').href, card.maps_url);
  assert.equal(box.querySelector('.nearby').children[1].href, '#');
  await btn.events.click();
  assert.equal(h.posts.at(-1).options.body.get('question'), 'Giá vé bao nhiêu?');
  h.context.file = photo('b.jpg');
  await h.run('handleFile(file)');
  assert.equal(box.hidden, true);
});

const answeredResponse = (answer) => ({
  ok: true,
  status: 200,
  json: async () => ({ known: true, landmark: 'A', answer }),
});

test('successful follow-ups archive the original answer nodes and keep only the latest answer in the main view', async () => {
  let number = 0;
  const h = harness(() => Promise.resolve(answeredResponse(`Answer ${++number}`)));
  h.context.file = photo('a.jpg');
  await h.run('handleFile(file)');
  const latest = h.elements.get('qaLog');
  const history = h.elements.get('qaHistory');
  const entries = h.elements.get('qaHistoryList');
  const count = h.elements.get('qaHistoryCount');

  await h.run("ask('First question')");
  const first = latest.firstElementChild;
  assert.equal(latest.children.length, 1);
  assert.equal(entries.children.length, 0);
  assert.equal(history.hidden, true);

  await h.run("ask('Second question')");
  const second = latest.firstElementChild;
  assert.equal(latest.children.length, 1);
  assert.notEqual(second, first);
  assert.equal(entries.children.length, 1);
  assert.equal(entries.children[0].tag, 'details');
  assert.equal(Boolean(entries.children[0].open), false);
  assert.equal(entries.children[0].firstElementChild.tag, 'summary');
  assert.equal(entries.children[0].firstElementChild.textContent, 'First question');
  assert.equal(entries.children[0].querySelector('.qa-item'), first);
  assert.equal(history.hidden, false);
  assert.equal(Boolean(history.open), false);
  assert.equal(Number(count.textContent), 1);

  await h.run("ask('Third question')");
  assert.equal(latest.children.length, 1);
  assert.equal(latest.firstElementChild.querySelector('.qa-q').textContent, 'Third question');
  assert.equal(entries.children.length, 2);
  assert.equal(Number(count.textContent), 2);
  const savedNodes = entries.children.map(entry => entry.querySelector('.qa-item'));
  assert.equal(savedNodes.filter(node => node === first).length, 1);
  assert.equal(savedNodes.filter(node => node === second).length, 1);
  assert.equal(h.elements.get('feedbackQ').children.length, 3);
});

test('a failed or cancelled follow-up restores the previous answer without adding a history or feedback entry', async () => {
  let attempt = 0;
  const h = harness((url, options) => {
    attempt += 1;
    if (attempt === 2) return Promise.resolve({
      ok: false, status: 503, json: async () => ({ error: 'Please retry' }),
    });
    if (attempt === 3) return new Promise((resolve, reject) => {
      options.signal.addEventListener('abort', () => reject(new Error('aborted')));
    });
    return Promise.resolve(answeredResponse(attempt === 1 ? 'Original answer' : 'New answer'));
  });
  h.context.file = photo('a.jpg');
  await h.run('handleFile(file)');
  await h.run("ask('Original question')");
  const latest = h.elements.get('qaLog');
  const original = latest.firstElementChild;
  const entries = h.elements.get('qaHistoryList');

  await h.run("ask('Failed question')");
  assert.deepEqual(latest.children, [original]);
  assert.equal(entries.children.length, 0);
  assert.equal(h.elements.get('qaHistory').hidden, true);
  assert.deepEqual(h.elements.get('feedbackQ').children.map(option => option.textContent), ['Original question']);

  const pending = h.run("ask('Cancelled question')");
  assert.equal(latest.children.includes(original), true);
  assert.equal(entries.children.length, 0);
  h.elements.get('cancelBtn').events.click();
  await pending;
  assert.deepEqual(latest.children, [original]);
  assert.equal(entries.children.length, 0);
  assert.equal(h.run('busy'), false);

  await h.run("ask('Successful retry')");
  assert.equal(latest.children.length, 1);
  assert.equal(latest.firstElementChild.querySelector('.qa-q').textContent, 'Successful retry');
  assert.equal(entries.children.length, 1);
  assert.equal(entries.children[0].querySelector('.qa-item'), original);
  assert.deepEqual(h.elements.get('feedbackQ').children.map(option => option.textContent), ['Successful retry', 'Original question']);
  assert.equal(Number(h.elements.get('qaHistoryCount').textContent), 1);
});

test('a delayed description updates its archived answer and feedback without changing the current place', async () => {
  const description = deferred();
  let question = 0;
  const h = harness((url) => {
    if (url === '/api/describe') return description.promise;
    if (url === '/api/feedback') return Promise.resolve({ ok: true, json: async () => ({}) });
    question++;
    return Promise.resolve({ ok: true, json: async () => question === 1
      ? { known: false, open_world_pending: true, image_id: 'abc' }
      : { known: true, landmark: 'Current place', answer: 'Current answer' } });
  });
  h.context.file = photo('a.jpg');
  await h.run('handleFile(file)');
  await h.run("ask('First question')");
  await h.run("ask('Second question')");
  description.resolve({ ok: true, json: async () => ({
    answer: 'The completed description', landmark: 'Described place',
    answer_source: 'open_world_vlm', open_world_resolved: true,
  }) });
  await flush();
  assert.equal(h.elements.get('placeName').textContent, 'Current place');
  const archived = h.elements.get('qaHistoryList').firstElementChild.querySelector('.qa-a');
  assert.equal(archived.children.map(node => node.textContent).join(''), 'The completed description');
  h.elements.get('feedbackQ').value = '0';
  h.elements.get('feedbackForm').events.submit({ preventDefault() {} });
  await flush();
  const body = h.posts.at(-1).options.body;
  assert.equal(body.get('question'), 'First question');
  assert.equal(body.get('answer'), 'The completed description');
  assert.equal(body.get('landmark'), 'Described place');
  assert.equal(body.get('answer_source'), 'open_world_vlm');
});

test('choosing another photo clears the latest answer and closes and resets question history', async () => {
  const h = harness();
  h.context.file = photo('a.jpg');
  await h.run('handleFile(file)');
  await h.run("ask('First photo question one')");
  await h.run("ask('First photo question two')");
  const history = h.elements.get('qaHistory');
  history.open = true;
  const saved = h.elements.get('qaHistoryList').children[0];

  h.context.file = photo('b.jpg');
  await h.run('handleFile(file)');
  assert.equal(h.elements.get('qaLog').children.length, 0);
  assert.equal(h.elements.get('qaHistoryList').children.length, 0);
  assert.equal(saved.isConnected, false);
  assert.equal(history.hidden, true);
  assert.equal(history.open, false);
  assert.equal(Number(h.elements.get('qaHistoryCount').textContent), 0);
  assert.equal(h.elements.get('feedbackQ').children.length, 0);

  await h.run("ask('Second photo question')");
  assert.equal(h.elements.get('qaLog').children.length, 1);
  assert.equal(h.elements.get('qaHistoryList').children.length, 0);
  assert.equal(history.hidden, true);
});

test('a long answer can expand and collapse without losing text, and its control disappears when it fits', async () => {
  let notifyResize;
  const h = harness(() => Promise.resolve(answeredResponse('A complete answer that must remain available.')), {
    getComputedStyle: () => ({ lineHeight: '20px' }),
    ResizeObserver: class {
      constructor(callback) { notifyResize = callback; }
      observe() {}
      disconnect() {}
    },
  });
  h.context.file = photo('a.jpg');
  await h.run('handleFile(file)');
  await h.run("ask('Tell me more')");
  const item = h.elements.get('qaLog').firstElementChild;
  const answer = item.querySelector('.qa-a');
  const toggle = item.querySelector('.qa-more');
  const originalContent = [...answer.children];
  answer.clientHeight = 140;
  answer.scrollHeight = 360;
  notifyResize([{ target: answer }]);
  assert.equal(toggle.hidden, false);
  assert.equal(toggle['aria-controls'], answer.id);
  assert.equal(toggle['aria-expanded'], 'false');

  toggle.events.click();
  assert.equal(toggle['aria-expanded'], 'true');
  assert.equal(answer.classList.contains('qa-expanded'), true);
  assert.deepEqual(answer.children, originalContent);
  toggle.events.click();
  assert.equal(toggle['aria-expanded'], 'false');
  assert.equal(answer.classList.contains('qa-expanded'), false);
  assert.deepEqual(answer.children, originalContent);

  answer.clientHeight = 80;
  answer.scrollHeight = 80;
  notifyResize([{ target: answer }]);
  assert.equal(toggle.hidden, true);
  assert.equal(toggle['aria-expanded'], 'false');
});

test('follow-up suggestions skip questions already asked about this photo', async () => {
  const h = harness(() => Promise.resolve({ ok: true, json: async () => ({ known: true, landmark: 'A', answer: 'OK' }) }));
  h.context.file = photo('a.jpg');
  await h.run('handleFile(file)');
  const chips = () => h.elements.get('followChips').children.map((c) => c.textContent);
  await h.run("ask('Xây dựng năm nào?')");
  assert.deepEqual(chips(), ['Kiến trúc có gì đặc biệt?', 'Giờ mở cửa và giá vé?', 'Lịch sử của nơi này?']);
  assert.equal(h.elements.get('followBox').hidden, false);
  await h.run("ask('Giờ mở cửa và giá vé?')");
  assert.deepEqual(chips(), ['Kiến trúc có gì đặc biệt?', 'Lịch sử của nơi này?']);
  h.context.file = photo('b.jpg');
  await h.run('handleFile(file)');
  assert.equal(h.elements.get('followBox').hidden, true);
});

test('the intro band lists every supported landmark from the server', async () => {
  const h = harness((url) => Promise.resolve({ ok: true, json: async () => (url.endsWith('/api/landmarks')
    ? { landmarks: [{ name: 'Chợ Bến Thành', district: 'Quận 1' }, { name: 'Landmark 81', district: 'Bình Thạnh' }] } : {}) }));
  const btn = h.elements.get('showAllPlaces');
  await btn.events.click();
  const list = h.elements.get('introText').querySelector('.place-list');
  assert.deepEqual(list.children.map((li) => li.textContent), ['Chợ Bến Thành (Quận 1)', 'Landmark 81 (Bình Thạnh)']);
  assert.equal(btn.hidden, true);
});

test('the featured landmark cycles through its own photos and links to the map', () => {
  const h = harness();
  const first = h.elements.get('featuredName').textContent;
  assert.ok(first);
  assert.match(h.elements.get('featuredImg').src, /^featured\//);
  h.elements.get('featuredNext').events.click();
  assert.notEqual(h.elements.get('featuredName').textContent, first);
  assert.match(h.elements.get('featuredMap').href, /^https:\/\/www\.google\.com\/maps\/search\//);
  assert.match(h.elements.get('featuredCredit').textContent, /^Ảnh: .+ \/ (CC|Public)/);
});

