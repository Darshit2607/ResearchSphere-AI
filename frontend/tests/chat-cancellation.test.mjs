import assert from 'node:assert/strict'
import test from 'node:test'
import { chromium } from 'playwright'
import { createServer } from 'vite'

async function openChatPage(t) {
  const server = await createServer({
    cacheDir: 'node_modules/.vite-browser-tests',
    server: { host: '127.0.0.1', port: 5183, strictPort: false },
  })
  t.after(() => server.close())
  await server.listen()
  const browser = await chromium.launch({ channel: process.env.PLAYWRIGHT_CHANNEL })
  t.after(() => browser.close())
  const page = await browser.newPage()
  return { page, base: server.resolvedUrls.local[0] }
}

test('web references reopen saved excerpts and link only to safe source URLs', async (t) => {
  const { page, base } = await openChatPage(t)
  const url = 'https://example.org/study?year=2025'
  const source = {
    ref: 1, document_id: null, page: null, name: 'Maple report',
    excerpt: 'Maple trees were surveyed.', url,
  }
  const messages = [
    { id: 1, role: 'assistant', content: 'Trees [1].', citations: [source] },
    { id: 2, role: 'assistant', content: 'Unsafe [2].',
      citations: [{ ...source, ref: 2, name: 'Unsafe', url: 'javascript:alert(1)' }] },
    { id: 3, role: 'assistant', content: 'PDF [3].',
      citations: [{ ref: 3, document_id: null, page: 7, name: 'old.pdf', excerpt: 'Saved page.' }] },
  ]
  await page.route('**/api/**', (route) =>
    route.fulfill({ json: route.request().url().endsWith('/messages') ? messages : [] }),
  )
  await page.goto(base + 'chat/saved')
  const link = page.getByRole('link', { name: '[1] example.org' })
  assert.equal(await link.getAttribute('href'), url)
  assert.equal(await link.getAttribute('target'), '_blank')
  assert.match(await link.getAttribute('rel'), /noreferrer/)
  assert.equal(await page.locator('a.source-chip').count(), 1)
  assert.equal(await page.getByText('[3] old.pdf · p. 7', { exact: true }).count(), 1)
  await page.getByRole('button', { name: '[1]', exact: true }).click()
  await page.getByText('Maple trees were surveyed.', { exact: true }).waitFor()
  assert.equal(await page.getByRole('link', { name: 'Open web source' }).getAttribute('href'), url)
  assert.equal(await page.getByText('Original document removed').count(), 0)
})

test('stop twice, retry immediately, and ignore late stream events', async (t) => {
  const { page, base } = await openChatPage(t)
  await page.route('**/api/**', async (route) => {
    const path = new URL(route.request().url()).pathname
    const body = path === '/api/documents'
      ? [{ id: 'doc', name: 'study.pdf', status: 'Ready' }]
      : []
    await route.fulfill({ json: body })
  })
  // Keep aborted readers unsettled until the next turn starts. A stopped request
  // may still have buffered status, answer, or failure events to deliver.
  await page.addInitScript(() => {
    const fetch = window.fetch.bind(window)
    window.turns = []
    window.fetch = (input, options) => {
      const url = new URL(String(input), location.href)
      if (!url.pathname.endsWith('/stream')) return fetch(input, options)
      const body = new ReadableStream({
        start(controller) {
          const send = (event) => controller.enqueue(new TextEncoder().encode(JSON.stringify(event) + '\n'))
          window.turns.push({
            params: Object.fromEntries(url.searchParams),
            signal: options.signal,
            send,
            end: () => controller.close(),
            fail: () => controller.error(new Error('Late failure')),
          })
          send({ type: 'status', text: 'Generating' })
        },
      })
      return Promise.resolve(new Response(body))
    }
  })
  await page.goto(base + 'chat/same-chat')
  const input = page.getByRole('textbox', { name: 'Your question' })
  const send = page.getByRole('button', { name: 'Send question' })
  const stop = page.getByRole('button', { name: 'Stop generation' })
  await input.fill('First question')
  await send.click()
  for (const [i, draft] of ['Second question', 'Final question'].entries()) {
    await page.waitForFunction((n) => window.turns.length === n, i + 1)
    await input.fill(draft)
    await stop.click()
    assert.equal(await input.inputValue(), draft)
    assert.equal(await send.isEnabled(), true)
    assert.equal(await page.evaluate((n) => window.turns[n].signal.aborted, i), true)
    await send.click()
    await page.waitForFunction((n) => window.turns.length === n, i + 2)
    assert.equal(await page.evaluate((n) =>
      window.turns[n + 1].params.replaces === window.turns[n].params.turn_id, i), true)
    await page.evaluate((n) => {
      const old = window.turns[n]
      old.send({ type: 'status', text: 'Stale progress' })
      if (n === 0) {
        old.send({ type: 'answer', message: { id: 1, content: 'Stale answer', citations: [] } })
        old.end()
      } else old.fail()
    }, i)
    await stop.waitFor()
  }
  await page.evaluate(() => {
    const current = window.turns[2]
    current.send({ type: 'answer', message: {
      id: 3, role: 'assistant', content: 'Final finding [1].', created_at: '',
      citations: [{ ref: 1, document_id: 'doc', name: 'study.pdf', page: 1, excerpt: 'Final finding' }],
    } })
    current.end()
  })
  await page.getByRole('button', { name: '[1]', exact: true }).waitFor()
  const messages = page.locator('.message.user')
  assert.equal(await messages.count(), 1)
  assert.match(await messages.textContent(), /Final question$/)
  assert.equal(await page.getByText(/Stale answer|Stale progress|Late failure/).count(), 0)
  assert.equal(await stop.count(), 0)
  await input.fill('Another question')
  assert.equal(await send.isEnabled(), true)
})

test('new chat can send with no documents and the picker accepts an empty selection', async (t) => {
  const { page, base } = await openChatPage(t)
  let loadLibrary
  const library = new Promise((resolve) => { loadLibrary = resolve })
  const choices = []
  const history = []
  await page.route('**/api/**', async (route) => {
    const request = route.request()
    const path = new URL(request.url()).pathname
    if (path === '/api/documents') {
      await library
      return route.fulfill({ json: [{ id: 'doc', name: 'study.pdf', status: 'Ready' }] })
    }
    if (path === '/api/conversations' && request.method() === 'POST') {
      return route.fulfill({ json: { id: 'new-chat' } })
    }
    if (path.endsWith('/stream')) {
      const { document_ids, question } = request.postDataJSON()
      choices.push(document_ids)
      const message = { id: history.length + 2, role: 'assistant', content: 'Hello!', citations: [], created_at: '' }
      history.push({ ...message, id: message.id - 1, role: 'user', content: question }, message)
      return route.fulfill({ contentType: 'application/x-ndjson', body: JSON.stringify({ type: 'answer', message }) + '\n' })
    }
    return route.fulfill({ json: path.endsWith('/messages') ? history : [] })
  })
  await page.goto(base + 'chat')
  const input = page.getByRole('textbox', { name: 'Your question' })
  await input.fill('Hello')
  await page.getByRole('button', { name: 'Send question' }).click()
  await page.waitForURL('**/chat/new-chat')
  assert.deepEqual(choices, [[]])
  loadLibrary()
  await page.getByRole('button', { name: 'Select documents' }).click()
  await page.getByRole('checkbox', { name: 'study.pdf' }).check()
  await page.getByRole('checkbox', { name: 'study.pdf' }).uncheck()
  await page.getByRole('button', { name: 'Done' }).click()
  await input.fill('Thanks')
  await input.press('Enter')
  await page.locator('.message.assistant').nth(1).waitFor()
  assert.deepEqual(choices, [[], []])
})
