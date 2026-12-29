/* SongMitra: conversation, moods, filters and songs. */

'use strict';

const API = window.location.origin;   // the backend serves this page
const STORAGE_KEY = 'songmitra-chat';
const THEME_KEY = 'songmitra-theme';
const INDIAN_LANGUAGES = ['hindi', 'punjabi', 'tamil', 'telugu', 'malayalam'];

const $ = id => document.getElementById(id);
const root = document.documentElement;
const app = $('app'), log = $('chatMessages'), input = $('chatInput'), sendButton = $('sendButton'), side = $('side');
const filters = { region: $('filterCountry'), language: $('filterLanguage'), genre: $('filterGenre') };

// How each mood sounds: energy and happiness from 0 to 1, as in the backend. An answer gets the
// colour of the nearest one. The last number is how many waves are drawn on the button.
const MOODS = {
  calm:      { energy: .25, valence: .55, waves: 2 },
  happy:     { energy: .65, valence: .85, waves: 5 },
  sad:       { energy: .30, valence: .15, waves: 1.5 },
  romantic:  { energy: .42, valence: .68, waves: 3 },
  energetic: { energy: .82, valence: .60, waves: 8 },
  party:     { energy: .90, valence: .85, waves: 10 },
  workout:   { energy: .90, valence: .35, waves: 13 },
  study:     { energy: .25, valence: .35, waves: 4 },
};

// Buttons under the songs: what they change, and by how much
const REFINEMENTS = {
  energy:  { label: 'More energy', title: 'With more energy', text: 'Same again, but with more energy', energy: .25, valence: 0 },
  calm:    { label: 'Calmer', title: 'Calmer', text: 'Same again, but calmer',           energy: -.25, valence: 0 },
  happier: { label: 'Happier', title: 'Happier', text: 'Same again, but happier',          energy: 0, valence: .25 },
  sadder:  { label: 'Sadder', title: 'Sadder', text: 'Same again, but sadder',           energy: 0, valence: -.25 },
};

// ---------------------------------------------------------------- Helpers

/** Escape text before it joins an HTML string. */
function esc(value) {
  return String(value ?? '').replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
}

const capital = text => text.charAt(0).toUpperCase() + text.slice(1);

/** Average of a measurement over several songs, or null if none has it (songs from iTunes). */
function average(songs, key) {
  const values = songs.map(({ song }) => song[key]).filter(value => value != null);
  return values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : null;
}

/** Spotify track ID of a song, or null for songs that came from iTunes. */
const spotifyId = song => (/^[A-Za-z0-9]{22}$/.test(song.id) ? song.id : null);
const canPlay = song => Boolean(spotifyId(song) || /^https:\/\//.test(song.preview_url || ''));
const coverHtml = song => (/^https:\/\//.test(song.cover_url || '') ? `<img src="${esc(song.cover_url)}" alt="" />` : '');

/** A wave line, repeated so that it can also slide along while searching. */
function waveHtml(waves, height) {
  const points = [];
  for (let x = 0; x <= 240; x += 1) {
    points.push(`${x},${(12 - Math.sin(x / 240 * waves * 2 * Math.PI) * height * 10).toFixed(1)}`);
  }
  return `<svg class="wave" viewBox="0 0 240 24" preserveAspectRatio="none" aria-hidden="true"><path d="M${points.join('L')}"/></svg>`;
}

const ICONS = {
  play: '<svg viewBox="0 0 24 24" fill="currentColor"><path d="M7 4v16l13-8z"/></svg>',
  stop: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round"><path d="m6 6 12 12M18 6 6 18"/></svg>',
  like: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 20.500 3.900 12.400a5.200 5.200 0 0 1 7.400-7.400l.7.800.7-.8a5.200 5.200 0 0 1 7.400 7.400z"/></svg>',
  dislike: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M7 3h10.500a2 2 0 0 1 2 1.700l1.200 7.500a2 2 0 0 1-2 2.300H14l1 4.500a2 2 0 0 1-3.700 1.400L7 14zM7 3H3.500v11H7"/></svg>',
  similar: '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="10.500" cy="10.500" r="6.500"/><path d="m20 20-4.800-4.800"/></svg>',
};

// ---------------------------------------------------------------- State

/** The chat is kept until the tab is closed, so a reload shows what the server remembers. */
function loadChat() {
  try {
    const saved = JSON.parse(sessionStorage.getItem(STORAGE_KEY));
    if (saved && saved.sessionId && Array.isArray(saved.messages)) return saved;
  } catch { /* storage blocked or damaged: start a new chat */ }
  const id = `session_${Date.now()}_${Math.random().toString(36).slice(2, 9)}`;
  return { sessionId: id, messages: [], filters: {} };
}

function saveChat() {
  try {
    sessionStorage.setItem(STORAGE_KEY, JSON.stringify(chat));
  } catch { /* storage blocked or full: the chat just won't survive a reload */ }
}

const chat = loadChat();   // messages: {role: 'user' | 'bot', text, title?, mood?, songs?}
let sending = false;

// ---------------------------------------------------------------- Theme

const systemDark = matchMedia('(prefers-color-scheme: dark)');
const isDark = () => (root.dataset.theme ? root.dataset.theme === 'dark' : systemDark.matches);

function showTheme() {
  $('themeBtn').textContent = isDark() ? 'Light theme' : 'Dark theme';
  document.querySelector('meta[name="theme-color"]').content = isDark() ? '#131217' : '#ffffff';
}
$('themeBtn').addEventListener('click', () => {
  root.dataset.theme = isDark() ? 'light' : 'dark';
  try { localStorage.setItem(THEME_KEY, root.dataset.theme); } catch { /* storage blocked */ }
  showTheme();
});
systemDark.addEventListener('change', showTheme);

// ---------------------------------------------------------------- Connection

function setStatus(state, text) {
  $('status').dataset.state = state;
  $('statusLabel').textContent = text;
}

async function checkHealth() {
  try {
    const res = await fetch(`${API}/health`, { signal: AbortSignal.timeout(6000) });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    setStatus('ok', `${Number(data.catalog_size).toLocaleString('en')} songs, answers by ${capital(String(data.llm_provider))}`);
  } catch {
    setStatus('error', 'Offline: the server is not answering');
  }
}

// ---------------------------------------------------------------- Songs

function songHtml(rec, message, index) {
  const { song } = rec;
  const title = esc(song.title);
  const why = (rec.reasons || []).slice(0, 2).map(r => esc(capital(r.trim().replace(/\.$/, '')))).join('. ');
  const act = (name, label, pressed) => `
    <button type="button" class="act" data-act="${name}" ${pressed == null ? '' : `aria-pressed="${pressed}"`} aria-label="${label}: ${title}">
      ${ICONS[name]}<span>${label}</span>
    </button>`;
  return `
    <li class="song" data-message="${message}" data-index="${index}">
      <button type="button" class="cover" data-act="play" ${canPlay(song) ? `aria-label="Play ${title}" title="Play"` : 'disabled aria-label="No preview"'}>
        <span class="art">${coverHtml(song)}</span>
        ${canPlay(song) ? `<span class="play">${ICONS.play}</span>` : ''}
      </button>
      <div>
        <h3>${title}</h3>
        <p class="artist">${esc(song.artist)}${song.year ? `, ${esc(song.year)}` : ''}</p>
        ${why && `<p class="why">${why}.</p>`}
      </div>
      <div class="acts">
        ${act('like', 'Like', rec.feedback === 'like')}
        ${act('dislike', 'Dislike', rec.feedback === 'dislike')}
        ${act('similar', 'Similar')}
      </div>
      <div class="player"></div>
    </li>`;
}

/** How the songs sound on average, as four labelled bars. */
function soundHtml(songs) {
  const bars = [['energy', 'Energy'], ['valence', 'Happiness'], ['danceability', 'Danceable'], ['acousticness', 'Acoustic']]
    .map(([key, label]) => [label, average(songs, key)])
    .filter(([, value]) => value != null)
    .map(([label, value]) => {
      const percent = `${Math.round(value * 100)}%`;
      return `<div style="--value:${percent}"><span>${label} <b>${percent}</b></span><i></i></div>`;
    });
  return bars.length ? `<div class="sound" role="group" aria-label="How these songs sound on average">${bars.join('')}</div>` : '';
}

/** The mood these songs sound like most, or '' if they have no measurements. */
function moodOf(songs) {
  const energy = average(songs, 'energy'), valence = average(songs, 'valence');
  if (energy == null || valence == null) return '';
  const distance = mood => Math.hypot(mood.energy - energy, mood.valence - valence);
  return Object.keys(MOODS).reduce((best, name) => (distance(MOODS[name]) < distance(MOODS[best]) ? name : best));
}

const songElement = (message, index) => log.querySelector(`.song[data-message="${message}"][data-index="${index}"]`);

/** Many songs in the database have no cover address, so ask Spotify's public oEmbed service. */
function loadMissingCovers(message) {
  chat.messages[message].songs.forEach(async ({ song }, index) => {
    if (song.cover_url || !spotifyId(song)) return;
    try {
      const track = encodeURIComponent(`https://open.spotify.com/track/${song.id}`);
      const res = await fetch(`https://open.spotify.com/oembed?url=${track}`);
      if (!res.ok) return;
      song.cover_url = (await res.json()).thumbnail_url;
      saveChat();
      songElement(message, index).querySelector('.art').innerHTML = coverHtml(song);
    } catch { /* offline or blocked: the plain colour stays */ }
  });
}

/** Open or close the player of a song: Spotify's own player, or the iTunes preview. */
function togglePlayer(element, song) {
  const wasOpen = element.classList.contains('playing');
  log.querySelectorAll('.song.playing').forEach(other => {
    other.classList.remove('playing');
    other.querySelector('.player').replaceChildren();
    other.querySelector('.play').innerHTML = ICONS.play;
    other.querySelector('.cover').title = 'Play';
  });
  if (wasOpen) return;

  const id = spotifyId(song);
  const query = encodeURIComponent(`${song.artist} ${song.title}`);
  element.classList.add('playing');
  element.querySelector('.play').innerHTML = ICONS.stop;
  element.querySelector('.cover').title = 'Close the player';
  element.querySelector('.player').innerHTML = `
    ${id
      ? `<iframe src="https://open.spotify.com/embed/track/${id}" allow="autoplay; encrypted-media" title="Spotify player: ${esc(song.title)}"></iframe>`
      : `<audio src="${esc(song.preview_url)}" controls autoplay></audio>`}
    <p class="links">Full song:
      <a href="https://open.spotify.com/${id ? `track/${id}` : `search/${query}`}" target="_blank" rel="noopener noreferrer">Spotify</a>
      <a href="https://www.youtube.com/results?search_query=${query}" target="_blank" rel="noopener noreferrer">YouTube</a>
    </p>`;
}

function showFeedback(element, rec, feedback) {
  rec.feedback = feedback;
  for (const name of ['like', 'dislike']) {
    element.querySelector(`[data-act="${name}"]`).setAttribute('aria-pressed', feedback === name);
  }
  saveChat();
}

/** Show the likes and dislikes the server understood from a message such as "I like the second one". */
function showSaidFeedback(feedback) {
  chat.messages.forEach(({ songs = [] }, message) => songs.forEach((rec, index) => {
    if (feedback[rec.song.id]) showFeedback(songElement(message, index), rec, feedback[rec.song.id]);
  }));
}

/** Save a like or dislike. It shows right away and is undone if saving fails. */
async function sendFeedback(element, rec, type) {
  const previous = rec.feedback;
  if (previous === type) return;

  showFeedback(element, rec, type);
  try {
    const res = await fetch(`${API}/api/v1/feedback`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: chat.sessionId, song_id: rec.song.id, feedback_type: type }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
  } catch (error) {
    console.error('[SongMitra] Feedback was not saved:', error);
    showFeedback(element, rec, previous);
  }
}

/** Ask for the same songs with more or less of something, measured from the current ones. */
function refine(name, message) {
  const { title, text, energy, valence } = REFINEMENTS[name];
  const { songs } = chat.messages[message];
  const from = { energy: average(songs, 'energy'), valence: average(songs, 'valence') };
  const shift = (value, change) => Number(Math.min(Math.max(value + change, .05), .95).toFixed(2));
  // Songs from iTunes have no measurements; then the words alone have to do
  const feel = from.energy == null || from.valence == null
    ? {} : { energy: shift(from.energy, energy), valence: shift(from.valence, valence) };
  sendMessage(text, { title, feel });
}

log.addEventListener('click', event => {
  const button = event.target.closest('button');
  if (!button) return;
  if (button.dataset.refine) {
    refine(button.dataset.refine, Number(button.closest('.refine').dataset.message));
    return;
  }
  const element = button.closest('.song');
  if (!element) return;
  const rec = chat.messages[element.dataset.message].songs[element.dataset.index];
  switch (button.dataset.act) {
    case 'play': togglePlayer(element, rec.song); break;
    case 'similar': sendMessage(`Find songs similar to "${rec.song.title}" by ${rec.song.artist}`, {
      title: `Songs like ${rec.song.title}`,
    }); break;
    default: sendFeedback(element, rec, button.dataset.act);
  }
});

// ---------------------------------------------------------------- Conversation

/** Show a question, with a wave until its answer is there. Returns the new part of the page. */
function showQuestion({ text, title = text, mood = '' }) {
  app.classList.add('started');
  $('intro').hidden = $('examples').hidden = true;
  input.placeholder = 'Ask for something else';
  const set = document.createElement('section');
  set.className = 'set';
  set.innerHTML = `<div class="answer" data-mood="${esc(mood)}"><h2>${esc(title)}</h2></div>`;
  log.append(set);
  return set;
}

/** Add the answer to its question, in the colour of the songs. */
function showAnswer(set, index) {
  const { text, songs = [] } = chat.messages[index];
  const answer = set.querySelector('.answer');
  answer.dataset.mood ||= moodOf(songs);
  answer.insertAdjacentHTML('beforeend', `<p>${esc(text)}</p>${soundHtml(songs)}`);
  if (!songs.length) return;
  set.insertAdjacentHTML('beforeend', `
    <ol class="songs" data-mood="${esc(answer.dataset.mood)}">${songs.map((rec, i) => songHtml(rec, index, i)).join('')}</ol>
    <div class="refine" data-message="${index}">
      <p>Not quite right?</p>
      ${Object.entries(REFINEMENTS).map(([name, { label }]) => `<button type="button" data-refine="${name}">${label}</button>`).join('')}
    </div>`);
  loadMissingCovers(index);
}

function showProblem(set, text) {
  set.querySelector('.answer').insertAdjacentHTML('beforeend', `<p><b>${esc(text)}</b></p>`);
}

function scrollToSet(set, behavior = 'smooth') {
  const top = set.getBoundingClientRect().top - log.getBoundingClientRect().top + log.scrollTop - 14;
  log.scrollTo({ top, behavior });
}

/**
 * Send a message and show the answer.
 * @param {string} text
 * @param {{title?: string, reset?: boolean, mood?: string, feel?: {energy: number, valence: number}}} [options]
 *   title: shorter heading for the page. reset: forget what earlier messages asked for. mood: the mood button used.
 *   feel: how the songs should measure.
 */
async function sendMessage(text, { title, reset = false, mood, feel } = {}) {
  text = text.trim();
  if (!text || sending) return;

  sending = true;
  sendButton.disabled = true;
  document.body.classList.add('busy');
  input.value = '';
  resizeInput();
  closeSheet();

  chat.messages.push({ role: 'user', text, title, mood });
  chat.filters = readFilters();
  saveChat();
  const set = showQuestion({ text, title, mood });
  const searching = document.createElement('div');
  searching.className = 'searching';
  searching.setAttribute('role', 'status');
  searching.setAttribute('aria-label', 'Finding songs');
  searching.innerHTML = waveHtml(16, .8);
  set.querySelector('.answer').append(searching);
  scrollToSet(set);

  try {
    const res = await fetch(`${API}/api/v1/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: AbortSignal.timeout(45000),
      body: JSON.stringify({
        message: text,
        session_id: chat.sessionId,
        filters: { ...chat.filters, ...feel },
        reset_preferences: reset,
      }),
    });
    const data = await res.json().catch(() => ({}));
    searching.remove();
    if (!res.ok) {
      showProblem(set, typeof data.detail === 'string' ? data.detail : `The server had a problem (${res.status}). Please try again.`);
      return;
    }
    chat.messages.push({ role: 'bot', text: data.message, songs: data.recommendations || [] });
    saveChat();
    showAnswer(set, chat.messages.length - 1);
    showSaidFeedback(data.feedback || {});
    scrollToSet(set);
  } catch (error) {
    searching.remove();
    if (error.name === 'TimeoutError') {
      showProblem(set, 'This took too long, so I stopped waiting. Please try again.');
    } else if (error instanceof TypeError) {
      showProblem(set, `The server is not answering. Check that it is running at ${API}, then try again.`);
      checkHealth();
    } else {
      showProblem(set, `Something went wrong: ${error.message}`);
    }
  } finally {
    sending = false;
    sendButton.disabled = false;
    document.body.classList.remove('busy');
    focusInput();
  }
}

// ---------------------------------------------------------------- Question box

function resizeInput() {
  input.style.height = 'auto';
  input.style.height = `${Math.min(input.scrollHeight, 140)}px`;
  input.style.overflowY = input.scrollHeight > 140 ? 'auto' : 'hidden';
}

/** Not on touch screens, where it would open the keyboard over the songs. */
function focusInput() {
  if (matchMedia('(hover: hover)').matches) input.focus({ preventScroll: true });
}

$('composer').addEventListener('submit', event => {
  event.preventDefault();
  if (input.value.trim()) sendMessage(input.value);
  else input.focus();
});
input.addEventListener('keydown', event => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    sendMessage(input.value);
  }
});
input.addEventListener('input', resizeInput);

$('examples').addEventListener('click', event => {
  if (event.target.matches('.example')) sendMessage(event.target.textContent);
});
$('newChatBtn').addEventListener('click', () => {
  sessionStorage.removeItem(STORAGE_KEY);
  window.location.reload();
});

// ---------------------------------------------------------------- Moods and filters

$('moods').querySelectorAll('.mood').forEach(button => {
  const { energy, waves } = MOODS[button.dataset.mood];
  button.insertAdjacentHTML('beforeend', waveHtml(waves, energy));
  button.addEventListener('click', () => sendMessage(button.dataset.message, {
    title: `${capital(button.dataset.mood)} songs`, mood: button.dataset.mood, reset: true,
  }));
});

/** Current filters as sent to the API; null means no restriction. */
function readFilters() {
  return Object.fromEntries(Object.entries(filters)
    .map(([name, select]) => [name, select.value === 'all' ? null : select.value]));
}

function showFilters() {
  const selects = Object.values(filters);
  selects.forEach(select => select.classList.toggle('chosen', select.value !== 'all'));
  $('filterActions').hidden = selects.every(select => select.value === 'all');
}

Object.values(filters).forEach(select => select.addEventListener('change', () => {
  // A language from the other region would never match anything, so the older choice gives way
  const { region, language } = readFilters();
  if (region && language && (region === 'india') !== INDIAN_LANGUAGES.includes(language)) {
    (select === filters.region ? filters.language : filters.region).value = 'all';
  }
  showFilters();
}));

$('filtersForm').addEventListener('submit', event => {
  event.preventDefault();
  const { region, language, genre } = readFilters();
  let request = genre ? `Recommend some ${genre} songs` : 'Recommend me some songs';
  if (language) request += ` in ${capital(language)}`;
  else if (region === 'india') request += ' from India';
  sendMessage(request, { reset: true });
});

$('filterResetBtn').addEventListener('click', () => {
  Object.values(filters).forEach(select => { select.value = 'all'; });
  showFilters();
  chat.filters = {};
  saveChat();
});

// On phones the moods and filters open from the bottom of the screen

function closeSheet() {
  side.classList.remove('open');
  $('sheetBtn').setAttribute('aria-expanded', 'false');
}
$('sheetBtn').addEventListener('click', () => {
  side.classList.add('open');
  $('sheetBtn').setAttribute('aria-expanded', 'true');
  $('sheetClose').focus();
});
$('sheetClose').addEventListener('click', () => { closeSheet(); $('sheetBtn').focus(); });
document.addEventListener('keydown', event => { if (event.key === 'Escape') closeSheet(); });

// ---------------------------------------------------------------- Start

showTheme();
for (const [name, select] of Object.entries(filters)) select.value = chat.filters[name] || 'all';
showFilters();

let lastSet;
chat.messages.forEach((message, index) => {
  if (message.role === 'user') lastSet = showQuestion(message);
  else if (lastSet) showAnswer(lastSet, index);
});
if (lastSet) scrollToSet(lastSet, 'instant');

checkHealth();
setInterval(checkHealth, 30000);
focusInput();
