// AI Council: sends one question to many free AI models, lets them critique each other, merges the best idea.
const http = require('http');
const fs = require('fs');
const path = require('path');
const PORT = process.env.PORT || 3000;
const PASSWORD = process.env.COUNCIL_PASSWORD || '';
const MOCK = process.env.MOCK === '1';
const TIMEOUT_MS = 90000;
process.on('uncaughtException', e => console.error('uncaught', e && e.message));
process.on('unhandledRejection', e => console.error('unhandled', e && e.message));
const withDeadline = (p, ms) => { let t; return Promise.race([p, new Promise((_, rj) => { t = setTimeout(() => rj(new Error('انتهت المهلة (النموذج بطيء)')), ms); })]).finally(() => clearTimeout(t)); };
const MAX_BODY = 1500000; // chars of input we accept
// approx max input chars each provider can take whole (free-tier limits); bigger inputs are read in chunks
const CAPS = { gemini: 700000, cohere: 300000, cloudflare: 40000, groq: 16000, 'groq-oss': 16000 };
const capOf = id => CAPS[id] || 40000;
function splitChunks(text, size) {
  const out = []; let i = 0;
  while (i < text.length) {
    let end = Math.min(i + size, text.length);
    if (end < text.length) { const nl = text.lastIndexOf('\n', end); if (nl > i + size * 0.5) end = nl; }
    out.push(text.slice(i, end)); i = end;
  }
  return out;
}
const sleep = ms => new Promise(r => setTimeout(r, ms));
async function askRetry(id, messages) {
  try { return await ask(id, messages); }
  catch (e) { if (e.status === 429 || /429|rate/i.test(e.message)) { await sleep(9000); return ask(id, messages); } throw e; }
}
// Ask one model about a possibly huge text: whole if it fits, else summarize chunks then answer from the summaries.
async function askBig(id, sys, question, send, name) {
  const cap = capOf(id);
  if (question.length <= cap) return askRetry(id, [{ role: 'system', content: sys }, { role: 'user', content: question }]);
  const chunks = splitChunks(question, Math.floor(cap * 0.7));
  if (chunks.length > 14) throw new Error('النص أكبر من قدرة هذا النموذج المجاني (' + question.length + ' حرف)، تم تخطيه');
  send({ type: 'notice', text: `${name}: النص طويل، يقرأه على ${chunks.length} أجزاء` });
  const sums = [];
  for (let i = 0; i < chunks.length; i++) {
    const s = await askRetry(id, [
      { role: 'system', content: 'هذا جزء من نص أو كود طويل. لخّص بدقة ما فيه: الوظائف والمنطق والمتغيرات المهمة وأي أخطاء أو مشاكل ظاهرة، واحتفظ بأسماء الدوال. حتى 180 كلمة.' },
      { role: 'user', content: `الجزء ${i + 1} من ${chunks.length}:\n${chunks[i]}` }]);
    sums.push(`[ملخص الجزء ${i + 1}]\n${s}`);
  }
  const edges = question.slice(0, 1200) + '\n...\n' + question.slice(-1200);
  return askRetry(id, [{ role: 'system', content: sys }, { role: 'user', content: `بداية ونهاية النص الأصلي (قد يحتوي طلب المستخدم):\n${edges}\n\nملخصات كل أجزاء النص الكامل:\n${sums.join('\n\n')}` }]);
}

const E = process.env;
const PROVIDERS = [
  { id: 'gemini', name: 'Google Gemini', key: E.GEMINI_API_KEY || E.GOOGLE_API_KEY, kind: 'gemini', model: E.GEMINI_MODEL || 'gemini-flash-latest', prefer: /gemini.*flash/ },
  { id: 'groq', name: 'Groq (Qwen)', key: E.GROQ_API_KEY, base: 'https://api.groq.com/openai/v1', model: E.GROQ_MODEL || 'llama-3.3-70b-versatile', prefer: /qwen|llama-[34]/ },
  { id: 'groq-oss', name: 'Groq (GPT-OSS)', key: E.GROQ_API_KEY, base: 'https://api.groq.com/openai/v1', model: E.GROQ_MODEL2 || 'openai/gpt-oss-120b', prefer: /gpt-oss/ },
  { id: 'mistral', name: 'Mistral', key: E.MISTRAL_API_KEY, base: 'https://api.mistral.ai/v1', model: E.MISTRAL_MODEL || 'mistral-small-latest', prefer: /mistral-(small|medium)/ },
  { id: 'cerebras', name: 'Cerebras', key: E.CEREBRAS_API_KEY, base: 'https://api.cerebras.ai/v1', model: E.CEREBRAS_MODEL || 'llama-3.3-70b', prefer: /llama|gpt-oss|qwen/ },
  { id: 'github', name: 'GitHub Models', key: E.GITHUB_MODELS_TOKEN, base: 'https://models.github.ai/inference', model: E.GITHUB_MODEL || 'openai/gpt-4.1-mini', prefer: /gpt-4/ },
  { id: 'nvidia', name: 'NVIDIA NIM', key: E.NVIDIA_API_KEY, base: 'https://integrate.api.nvidia.com/v1', model: E.NVIDIA_MODEL || 'meta/llama-3.3-70b-instruct', prefer: /llama.*70b/ },
  { id: 'cohere', name: 'Cohere', key: E.COHERE_API_KEY, base: 'https://api.cohere.ai/compatibility/v1', model: E.COHERE_MODEL || 'command-a-03-2025', prefer: /command/ },
 { id: 'cloudflare', name: 'Cloudflare Workers AI', key: E.CLOUDFLARE_API_TOKEN, base: 'https://api.cloudflare.com/client/v4/accounts/' + (E.CLOUDFLARE_ACCOUNT_ID || 'none') + '/ai/v1', model: E.CLOUDFLARE_MODEL || '@cf/meta/llama-3.3-70b-instruct-fp8-fast', prefer: /llama/ },
 { id: 'huggingface', name: 'Hugging Face', key: E.HF_TOKEN, base: 'https://router.huggingface.co/v1', model: E.HF_MODEL || 'Qwen/Qwen2.5-72B-Instruct', prefer: /qwen|llama/i },
];
const OR_KEY = E.OPENROUTER_API_KEY;
const OR_MAX = parseInt(E.OPENROUTER_MAX || '5', 10);

let orModels = [];
async function loadOpenRouter() {
  if (!OR_KEY) return;
  try {
    const r = await fetch('https://openrouter.ai/api/v1/models');
    const j = await r.json();
    orModels = j.data
      .filter(m => m.id.endsWith(':free') && (!m.architecture || (m.architecture.output_modalities || ['text']).join() === 'text'))
      .map(m => m.id).slice(0, OR_MAX);
  } catch (e) { console.error('openrouter list failed', e.message); }
}

function allModels() {
  const list = PROVIDERS.filter(p => p.key || MOCK).map(p => ({ id: p.id, name: p.name, model: p.model }));
  for (const m of orModels) list.push({ id: 'or:' + m, name: 'OpenRouter: ' + m.replace(':free', ''), model: m });
  if (MOCK && !orModels.length) list.push({ id: 'or:mock', name: 'OpenRouter: mock', model: 'mock' });
  return list;
}

async function fetchT(url, opts) {
  const ac = new AbortController();
  const t = setTimeout(() => ac.abort(), TIMEOUT_MS);
  try { return await fetch(url, { ...opts, signal: ac.signal }); } finally { clearTimeout(t); }
}

async function callOpenAI(base, key, model, messages, extraHeaders = {}) {
  const r = await fetchT(base + '/chat/completions', {
    method: 'POST',
    headers: { 'content-type': 'application/json', authorization: 'Bearer ' + key, ...extraHeaders },
    body: JSON.stringify({ model, messages, max_tokens: 800, temperature: 0.7 }),
  });
  const txt = await r.text();
  if (!r.ok) { const e = new Error(`HTTP ${r.status}: ${txt.slice(0, 160)}`); e.status = r.status; throw e; }
  let j; try { j = JSON.parse(txt); } catch (pe) { throw new Error('non-JSON ' + r.status + ' ' + r.url + ' ' + JSON.stringify(txt.slice(0, 80))); }
  const out = j.choices && j.choices[0] && j.choices[0].message && j.choices[0].message.content;
  if (!out) throw new Error('empty reply');
  return out.replace(/<think>[\s\S]*?<\/think>/g, '').trim();
}

async function callGemini(key, model, messages) {
  const sys = messages.filter(m => m.role === 'system').map(m => m.content).join('\n');
  const contents = messages.filter(m => m.role !== 'system').map(m => ({ role: m.role === 'assistant' ? 'model' : 'user', parts: [{ text: m.content }] }));
  const body = { contents, generationConfig: { maxOutputTokens: 1500, temperature: 0.7, thinkingConfig: { thinkingBudget: 0 } } };
  if (sys) body.systemInstruction = { parts: [{ text: sys }] };
  const r = await fetchT(`https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent`, {
    method: 'POST', headers: { 'content-type': 'application/json', 'x-goog-api-key': key }, body: JSON.stringify(body),
  });
  const txt = await r.text();
  if (!r.ok) { const e = new Error(`HTTP ${r.status}: ${txt.slice(0, 160)}`); e.status = r.status; throw e; }
  const j = JSON.parse(txt);
  const out = j.candidates && j.candidates[0] && j.candidates[0].content && j.candidates[0].content.parts.map(p => p.text || '').join('');
  if (!out) throw new Error('empty reply');
  return out.trim();
}

async function listCandidates(p) {
  // Ask the provider which models exist; return preferred ones first.
  let names;
  if (p.kind === 'gemini') {
    const r = await fetchT('https://generativelanguage.googleapis.com/v1beta/models?pageSize=200', { headers: { 'x-goog-api-key': p.key } });
    const j = await r.json();
    names = (j.models || []).filter(m => (m.supportedGenerationMethods || []).includes('generateContent')).map(m => m.name.replace('models/', ''));
  } else {
    const r = await fetchT(p.base + '/models', { headers: { authorization: 'Bearer ' + p.key } });
    const j = await r.json();
    names = (j.data || []).map(m => m.id);
  }
  const bad = /preview|exp|safeguard|prompt-guard|image|tts|thinking|embed|vision|audio|live|guard|whisper|lite|robotics|computer|learnlm|gemma/i;
  const good = names.filter(n => p.prefer.test(n) && !bad.test(n));
  const rest = names.filter(n => p.prefer.test(n) && bad.test(n) && !/guard|whisper|tts|embed/i.test(n));
  p.seen = names.slice(0, 40);
  return [...good, ...rest].slice(0, 4);
}

const chosen = {}; // cache of working model per provider
async function ask(id, messages) {
  if (MOCK) {
    await new Promise(r => setTimeout(r, process.env.MOCK_FAST ? 5 : 400 + Math.random() * 800));
    const last = messages[messages.length - 1].content;
    if (/ملخص نهائي|FINAL/.test(messages[0].content)) return '**الفكرة الأفضل (تجريبي):** ابدأ بخدمة صغيرة تحل مشكلة واحدة واضحة، جرّبها مع 5 عملاء، ثم وسّع.\n\n**اتفق عليه المجلس:** البدء صغيراً.\n**اختلفوا في:** طريقة التسعير.';
    if (/قيّم|critique/.test(messages[0].content)) return `الأفضل هو الجواب رقم 2 لأنه عملي. الجواب 1 عام أكثر من اللازم. الترتيب: 2، 3، 1.`;
    return `(رد تجريبي من ${id}) فكرة: ابدأ بخدمة صغيرة تحل مشكلة محددة، وجرّبها قبل أن تستثمر. ${last.slice(0, 40)}`;
  }
  if (id.startsWith('or:')) {
    const model = id.slice(3);
    return callOpenAI('https://openrouter.ai/api/v1', OR_KEY, model, messages, { 'X-Title': 'AI Council' });
  }
  const p = PROVIDERS.find(x => x.id === id);
  const run = model => p.kind === 'gemini' ? callGemini(p.key, model, messages) : callOpenAI(p.base, p.key, model, messages);
  const model = chosen[id] || p.model;
  try { return await run(model); }
  catch (e) {
    if (e.status === 404 || e.status === 400) { const first0 = e.message;
      const alts = (await listCandidates(p).catch(() => [])).filter(m => m !== model);
      for (const alt of alts) {
        try { const out = await run(alt); chosen[id] = alt; return out; } catch (e2) { e = e2; }
      }
      e.message = first0 + ' || ' + e.message + ' | models seen: ' + (p.seen || []).join(',').slice(0, 300);
    }
    throw e;
  }
}

const SYS_ANSWER = 'أنت عضو في مجلس مستشارين من نماذج ذكاء اصطناعي. أجب عن الطلب بأفضل فكرة عملية وواضحة، بنفس لغة المستخدم، بدون مقدمات طويلة (حتى 250 كلمة).';
const SYS_CRIT = 'قيّم (critique) الأجوبة التالية على الطلب. هي مجهولة المصدر. اذكر باختصار نقاط القوة والضعف لكل جواب، ثم رتّبها من الأفضل للأسوأ، واذكر أي فكرة ناقصة يجب إضافتها. حتى 200 كلمة. أجب بنفس لغة الطلب.';
const SYS_FINAL = 'أنت رئيس المجلس. اكتب الملخص النهائي (FINAL): الفكرة الأفضل بعد دمج أقوى ما في الأجوبة وتصحيح الضعف بناء على النقد. استخدم بنفس لغة المستخدم هذا الشكل: **الفكرة الأفضل:** ... ثم خطوات عملية قصيرة، ثم **اتفق عليه المجلس:** ... ثم **اختلفوا في:** ... . كن مختصراً وعملياً.';

async function council(question, ids, send) {
  const models = allModels().filter(m => ids.includes(m.id));
  if (!models.length) throw new Error('no models');
  send({ type: 'start', models: models.map(m => ({ id: m.id, name: m.name })) });
  // Stage 1
  const answers = {};
  await Promise.all(models.map(async m => {
    try {
      const a = await withDeadline(askBig(m.id, SYS_ANSWER, question, send, m.name), question.length > capOf(m.id) ? 240000 : 70000);
      answers[m.id] = a; send({ type: 'answer', id: m.id, name: m.name, text: a });
    } catch (e) { send({ type: 'answer_error', id: m.id, name: m.name, error: String(e.message).slice(0, 200) }); }
  }));
  const okIds = Object.keys(answers);
  if (!okIds.length) { send({ type: 'fatal', error: 'لم يرد أي نموذج. تحقق من المفاتيح أو حاول لاحقاً.' }); return; }
  // Stage 2
  const qShort = question.length > 3000 ? question.slice(0, 1500) + '\n...[نص طويل، تم اختصار العرض هنا فقط]...\n' + question.slice(-1500) : question;
  const labels = okIds.map((id, i) => `الجواب ${i + 1}:\n${answers[id].slice(0, 2500)}`).join('\n\n---\n\n');
  const critiques = {};
  if (okIds.length > 1) {
    send({ type: 'stage', stage: 'critique' });
    await Promise.all(okIds.map(async id => {
      const m = models.find(x => x.id === id);
      try {
        const c = await withDeadline(askRetry(id, [{ role: 'system', content: SYS_CRIT }, { role: 'user', content: `الطلب:\n${qShort}\n\n${labels}` }]), 60000);
        critiques[id] = c.slice(0, 1500); send({ type: 'critique', id, name: m.name, text: c });
      } catch (e) { send({ type: 'critique_error', id, name: m.name, error: String(e.message).slice(0, 200) }); }
    }));
  }
  // Stage 3: try each successful model as judge until one works
  send({ type: 'stage', stage: 'final' });
  const critText = Object.keys(critiques).map((id, i) => `نقد ${i + 1}:\n${critiques[id]}`).join('\n\n---\n\n');
  const prompt = `الطلب:\n${qShort}\n\n${labels}\n\n${critText ? 'النقد:\n' + critText : ''}`;
  const order = ['gemini', 'groq', 'groq-oss', 'mistral', ...okIds].filter((v, i, a) => okIds.includes(v) && a.indexOf(v) === i);
  for (const id of order) {
    try {
      const f = await withDeadline(askRetry(id, [{ role: 'system', content: SYS_FINAL }, { role: 'user', content: prompt }]), 60000);
      send({ type: 'final', judge: models.find(x => x.id === id).name, text: f }); return;
    } catch (e) { /* try next judge */ }
  }
  send({ type: 'fatal', error: 'فشل إنتاج الملخص النهائي.' });
}

const MIME = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.css': 'text/css', '.png': 'image/png' };
const server = http.createServer(async (req, res) => {
  const url = new URL(req.url, 'http://x');
  if (url.pathname === '/health') { res.end('ok'); return; }
  if (url.pathname === '/api/selftest') {
    // Reports only ok/fail per model (no content, no keys). Cached 10 minutes to protect free quotas.
    if (!global.__st || Date.now() - global.__st.t > 600000) {
      const out = {};
      await Promise.all(allModels().map(async m => {
        try { await ask(m.id, [{ role: 'user', content: 'Say hi in one word.' }]); out[m.name] = 'ok (' + (chosen[m.id] || m.model) + ')'; }
        catch (e) { out[m.name] = 'fail: ' + String(e.message).slice(0, 500); }
      }));
      global.__st = { t: Date.now(), out };
    }
    res.writeHead(200, { 'content-type': 'application/json; charset=utf-8' }); res.end(JSON.stringify(global.__st.out)); return;
  }
  if (url.pathname === '/api/models') {
    if (PASSWORD && req.headers['x-password'] !== PASSWORD) { res.writeHead(401).end(JSON.stringify({ error: 'password' })); return; }
    res.writeHead(200, { 'content-type': 'application/json' });
    res.end(JSON.stringify({ models: allModels() })); return;
  }
  if (url.pathname === '/api/check') {
    res.writeHead(200, { 'content-type': 'application/json' });
    res.end(JSON.stringify({ needsPassword: !!PASSWORD, ok: !PASSWORD || req.headers['x-password'] === PASSWORD })); return;
  }
  if (url.pathname === '/api/council' && req.method === 'POST') {
    if (PASSWORD && req.headers['x-password'] !== PASSWORD) { res.writeHead(401).end('{}'); return; }
    let body = ''; let tooBig = false;
    req.on('data', d => { if (!tooBig) { body += d; if (body.length > MAX_BODY) { tooBig = true; body = ''; } } });
    req.on('end', async () => {
      const jerr = (code, msg) => { res.writeHead(code, { 'content-type': 'application/json; charset=utf-8' }); res.end(JSON.stringify({ error: msg })); };
      if (tooBig) { jerr(413, 'النص كبير جداً (أكثر من 1.5 ميجا حرف)'); return; }
      let q;
      try { q = JSON.parse(body); } catch { jerr(400, 'طلب غير صالح'); return; }
      const question = String(q.question || '').slice(0, MAX_BODY).trim();
      if (!question) { jerr(400, 'النص فارغ'); return; }
      res.writeHead(200, { 'content-type': 'application/x-ndjson; charset=utf-8', 'cache-control': 'no-cache', 'x-accel-buffering': 'no' });
      let closed = false; res.on('close', () => { closed = true; });
      const send = o => { if (!closed) { try { res.write(JSON.stringify(o) + '\n'); } catch (e) {} } };
      const hb = setInterval(() => send({ type: 'ping' }), 8000);
      try { await council(question, Array.isArray(q.models) ? q.models : allModels().map(m => m.id), send); }
      catch (e) { send({ type: 'fatal', error: String(e.message) }); }
      clearInterval(hb);
      try { res.end(); } catch (e) {}
    });
    return;
  }
  if (url.pathname !== '/' && url.pathname !== '/index.html') { res.writeHead(404).end('not found'); return; }
  fs.readFile(path.join(__dirname, 'index.html'), (err, data) => {
    if (err) { res.writeHead(500).end('error'); return; }
    res.writeHead(200, { 'content-type': MIME['.html'] }); res.end(data);
  });
});
loadOpenRouter().finally(() => server.listen(PORT, () => console.log('council on', PORT, allModels().length, 'models')));
