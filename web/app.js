'use strict';
const byId = id => document.getElementById(id);
const flagInputs = [...document.querySelectorAll('[data-flag]')];
const tab = crypto.randomUUID();
const log = byId('messages');
const prompt = byId('prompt');
const status = text => { byId('status').textContent = text; };
let turns = [];
let active = 0;
let resident = '';
let busy = false;

function settings() {
  return {
    system: byId('system').value,
    max_tokens: byId('limit').valueAsNumber,
    depth: Number(byId('depth').value),
    stream: byId('stream').checked,
    return_ids: byId('ids').checked,
    flags: Object.fromEntries(flagInputs.map(input => [input.dataset.flag,
      input.type === 'checkbox' ? Number(input.checked) : input.valueAsNumber])),
  };
}

function identity(config) {
  return JSON.stringify([config.system, config.flags]);
}

function updateControls() {
  for (const control of document.querySelectorAll('button, textarea, select, input')) {
    control.disabled = busy;
  }
  const config = settings();
  byId('prepare').disabled = busy || !active || resident !== identity(config) ||
    !config.flags.FORGE_CHAT_ROLLING || !config.flags.FORGE_CHAT_PREFIX_REUSE;
  byId('evict').max = active;
}

function bubble(role, text, inactive = false) {
  const article = document.createElement('article');
  article.classList.add(role);
  if (inactive) article.classList.add('inactive');
  const name = document.createElement('small');
  name.textContent = (role === 'user' ? 'You' : 'Gemma') + (inactive ? ' · outside active context' : '');
  const content = document.createElement('p');
  content.textContent = text;
  article.append(name, content);
  log.append(article);
  return content;
}

function render() {
  log.replaceChildren();
  turns.forEach((turn, index) => {
    const inactive = index < turns.length - active;
    bubble('user', turn.user, inactive);
    const reply = bubble('assistant', turn.assistant, inactive);
    if (turn.result?.token_ids) {
      const details = document.createElement('details');
      const summary = document.createElement('summary');
      summary.textContent = 'Token IDs';
      const ids = document.createElement('pre');
      ids.textContent = JSON.stringify({prompt: turn.result.prompt_ids, output: turn.result.token_ids}, null, 2);
      details.append(summary, ids);
      reply.after(details);
    }
  });
  log.scrollTop = log.scrollHeight;
}

async function exchange(flags, request, onEvent) {
  const response = await fetch('/chat', {
    method: 'POST', headers: {'Content-Type': 'application/json', 'X-Companion': '1'},
    body: JSON.stringify({tab, flags, request}),
  });
  if (!response.ok) throw new Error(`Server returned HTTP ${response.status}`);
  let pending = '';
  let terminal;
  for await (const chunk of response.body.pipeThrough(new TextDecoderStream())) {
    const lines = (pending + chunk).split('\n');
    pending = lines.pop();
    for (const line of lines) {
      const event = JSON.parse(line);
      if (['error', 'transport_error', 'cancelled'].includes(event.event)) {
        throw new Error(event.message || 'Generation cancelled');
      }
      if (['response', 'prepared', 'reset'].includes(event.event)) terminal = event;
      onEvent(event);
    }
  }
  if (pending || !terminal) throw new Error('Incomplete reply from companion');
  return terminal;
}

async function run(action) {
  busy = true;
  updateControls();
  try {
    await action();
  } catch (error) {
    resident = '';
    status(error.message);
  } finally {
    busy = false;
    render();
    updateControls();
    prompt.focus();
  }
}

byId('compose').addEventListener('submit', event => {
  event.preventDefault();
  const text = prompt.value.trim();
  if (!text || busy) return;
  if (![byId('limit'), ...flagInputs].every(input => input.checkValidity() && input.value !== '')) {
    status('Enter a valid reply limit and roll headroom.');
    return;
  }
  const config = settings();
  const {system, flags, ...request} = config;
  if (resident === identity(config)) {
    request.text = text;
  } else {
    request.messages = system ? [{role: 'system', content: system}] : [];
    for (const turn of turns.slice(turns.length - active)) {
      request.messages.push({role: 'user', content: turn.user}, {role: 'assistant', content: turn.assistant});
    }
    request.messages.push({role: 'user', content: text});
  }
  run(async () => {
    bubble('user', text);
    const reply = bubble('assistant', '');
    status('Waiting for the companion…');
    const result = await exchange(flags, request, event => {
      window.dispatchEvent(new CustomEvent('companion-event', {detail: event}));
      if (event.event === 'started') status('Generating…');
      if (event.event === 'partial') reply.textContent = event.text;
      log.scrollTop = log.scrollHeight;
    });
    turns.push({user: text, assistant: result.text, result});
    active = result.window?.active_turn_ids.length ?? active + 1;
    resident = identity(config);
    prompt.value = '';
    status(`${result.output_tokens} reply tokens · ${result.cached_prompt_tokens} cached · ${active} active turns · ${(result.total_us / 1e6).toFixed(2)} s`);
  });
});

prompt.addEventListener('keydown', event => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    byId('compose').requestSubmit();
  }
});
document.querySelector('aside').addEventListener('input', updateControls);
byId('new').addEventListener('click', () => {
  turns = [];
  active = 0;
  resident = '';
  prompt.value = '';
  render();
  updateControls();
  status('New chat. Your settings are ready for the next message.');
  prompt.focus();
});
byId('prepare').addEventListener('click', () => {
  const input = byId('evict');
  if (!input.reportValidity() || !input.value) return;
  const count = input.valueAsNumber;
  run(async () => {
    status('Preparing the retained context…');
    const result = await exchange(settings().flags, {prepare: {evict_turns: count}}, () => {});
    status(`Prepared ${result.cached_prompt_tokens} prompt tokens for the predicted eviction.`);
  });
});

byId('export').addEventListener('click', () => {
  const url = URL.createObjectURL(new Blob([JSON.stringify({version: 1, settings: settings(), active, turns}, null, 2)],
    {type: 'application/json'}));
  const link = document.createElement('a');
  link.href = url;
  link.download = 'tensor-g5-chat.json';
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
byId('import').addEventListener('click', () => byId('file').click());
byId('file').addEventListener('change', event => {
  const file = event.target.files[0];
  event.target.value = '';
  if (!file) return;
  run(async () => {
    const data = JSON.parse(await file.text());
    const config = data.settings;
    // Older version 1 exports inherit the default for incremental masks.
    if (config?.flags && typeof config.flags === 'object' && !('FORGE_PREFILL_DELTA_MASK' in config.flags)) {
      config.flags.FORGE_PREFILL_DELTA_MASK = 1;
    }
    if (data.version !== 1 || !Array.isArray(data.turns) || !Number.isInteger(data.active) ||
        data.active < 0 || data.active > data.turns.length ||
        !data.turns.every(turn => typeof turn?.user === 'string' && typeof turn.assistant === 'string') ||
        typeof config?.system !== 'string' || ![0, 3].includes(config.depth) ||
        !Number.isInteger(config.max_tokens) || config.max_tokens < 1 || config.max_tokens > 4096 ||
        typeof config.stream !== 'boolean' || typeof config.return_ids !== 'boolean' ||
        !flagInputs.every(input => {
          const value = config.flags?.[input.dataset.flag];
          return Number.isInteger(value) && value >= 0 && value <= (input.type === 'checkbox' ? 1 : 4096);
        })) throw new Error('Invalid Tensor G5 chat export');
    byId('system').value = config.system;
    byId('limit').value = config.max_tokens;
    byId('depth').value = config.depth;
    byId('stream').checked = config.stream;
    byId('ids').checked = config.return_ids;
    flagInputs.forEach(input => {
      const value = config.flags[input.dataset.flag];
      if (input.type === 'checkbox') input.checked = Boolean(value);
      else input.value = value;
    });
    turns = data.turns;
    active = data.active;
    resident = '';
    prompt.value = '';
    status('Conversation imported. Send a message to resume it.');
  });
});
