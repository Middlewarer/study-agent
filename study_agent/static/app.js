'use strict';
const $ = (id) => document.getElementById(id);
const state = { notes: [], busy: false, mode: 'unconfigured' };

function node(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}

async function api(path, options = {}) {
  const response = await fetch(path, { ...options, headers: { 'Content-Type': 'application/json' } });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || 'Не удалось выполнить запрос. Повторите попытку.');
  return data;
}

function notify(message) { $('notice').textContent = message; }
function scrollToAnswer() {
  const area = document.querySelector('.chat-area');
  area.scrollTop = area.scrollHeight;
  if (window.innerWidth <= 720) $('chat-form').scrollIntoView({ block: 'end' });
}

function renderNotes() {
  $('notes').replaceChildren();
  $('note-count').textContent = state.notes.length;
  if (!state.notes.length) $('notes').append(node('p', 'empty-notes', 'Здесь пока пусто. Добавьте первый конспект — и задайте вопрос по нему.'));
  for (const note of state.notes) {
    const item = node('details', 'note');
    const summary = node('summary', '', note.title);
    const preview = node('p', 'note-preview', note.body);
    const remove = node('button', 'delete-note', 'Удалить конспект');
    remove.type = 'button';
    remove.addEventListener('click', async () => {
      remove.disabled = true;
      try {
        await api(`/api/notes/${note.id}`, { method: 'DELETE' });
        await refreshNotes();
        notify('Конспект удалён. Источники прошлых ответов остаются снимками на момент поиска.');
      } catch (error) { notify(error.message); remove.disabled = false; }
    });
    item.append(summary, preview, remove);
    $('notes').append(item);
  }
}

async function refreshNotes() { state.notes = await api('/api/notes'); renderNotes(); }
function openNote() { $('note-error').textContent = ''; $('note-dialog').showModal(); $('note-title').focus(); }
$('add-note').addEventListener('click', openNote);
$('add-note-bottom').addEventListener('click', openNote);
$('close-dialog').addEventListener('click', () => $('note-dialog').close());
$('note-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  $('save-note').disabled = true;
  $('note-error').textContent = '';
  try {
    await api('/api/notes', { method: 'POST', body: JSON.stringify({ title: $('note-title').value, body: $('note-body').value }) });
    await refreshNotes();
    $('note-dialog').close();
    $('note-form').reset();
    notify('Конспект сохранён. Теперь можно задать по нему вопрос.');
  } catch (error) { $('note-error').textContent = error.message; }
  finally { $('save-note').disabled = false; }
});

function renderAnswer(result) {
  const article = node('article', 'message agent');
  article.append(node('div', 'message-label', result.mode === 'demo' ? 'ТЕСТОВЫЙ ПОИСК · БЕЗ ИИ' : result.mode === 'local' ? '✳ STUDYAGENT · ЛОКАЛЬНАЯ LLM' : '✳ STUDYAGENT · LLM'));
  article.append(node('div', 'answer-text', result.answer));
  if (result.citations.length) {
    const sources = node('div', 'sources');
    for (const citation of result.citations) {
      const source = node('div', 'source');
      source.append(node('div', 'source-heading', `▤ ${citation.title} · ${citation.source_id}`), node('blockquote', '', citation.quote));
      sources.append(source);
    }
    article.append(sources);
  }
  if (result.trace.length) {
    const trace = node('details', 'trace');
    trace.append(node('summary', '', `Ход работы · ${result.trace.length} обращений к поиску`));
    result.trace.forEach((step, index) => trace.append(node('p', '', `${index + 1}. ${step.tool}${step.query ? ` («${step.query}»)` : ''}: ${step.ok ? (step.sources.length ? `источники ${step.sources.join(', ')}` : 'совпадений нет') : 'аргументы отклонены'}`)));
    article.append(trace);
  }
  $('messages').append(article);
}

$('chat-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  const question = $('question').value.trim();
  if (state.mode === 'unconfigured') { notify('Языковая модель не подключена. Настройте подключение и перезапустите приложение.'); return; }
  if (!question || state.busy) return;
  state.busy = true;
  $('send').disabled = true;
  $('question').disabled = true;
  $('welcome').hidden = true;
  notify('');
  $('messages').append(node('div', 'message user', question));
  const waiting = node('div', 'waiting', 'Ищу ответ в ваших конспектах…');
  $('messages').append(waiting);
  scrollToAnswer();
  try {
    const result = await api('/api/chat', { method: 'POST', body: JSON.stringify({ question }) });
    renderAnswer(result);
    $('question').value = '';
  } catch (error) { notify(error.message); }
  finally {
    waiting.remove(); state.busy = false; $('send').disabled = false; $('question').disabled = false;
    $('question').focus(); scrollToAnswer();
  }
});
$('question').addEventListener('keydown', (event) => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) { event.preventDefault(); $('chat-form').requestSubmit(); }
});
document.querySelectorAll('[data-question]').forEach((button) => button.addEventListener('click', () => {
  $('question').value = button.dataset.question;
  $('chat-form').requestSubmit();
}));
$('clear-chat').addEventListener('click', () => {
  if (state.busy) return;
  $('messages').replaceChildren(); $('welcome').hidden = false; notify(''); $('question').focus();
});

async function initialize() {
  try {
    const health = await api('/api/health');
    state.mode = health.mode;
    const labels = { demo: 'Тестовый поиск · без ИИ', live: 'LLM · подключение настроено', local: 'Локальная нейросеть · CPU', unconfigured: 'Модель не подключена' };
    $('mode').textContent = labels[health.mode] || 'Неизвестный режим';
    $('privacy-detail').textContent = health.mode === 'live' ? 'Вопрос и фрагменты передаются поставщику LLM.' : health.mode === 'local' ? 'Нейросеть работает на этом компьютере.' : 'Нейросеть не используется.';
    const unavailable = !['live', 'local', 'demo'].includes(health.mode);
    $('send').disabled = unavailable;
    $('question').disabled = unavailable;
    document.querySelectorAll('[data-question]').forEach((button) => { button.disabled = unavailable; });
    if (unavailable) notify('Языковая модель не подключена. Настройте подключение и перезапустите приложение.');
    await refreshNotes();
  } catch (error) { $('mode').textContent = 'Нет соединения'; notify(error.message); }
}
initialize();
