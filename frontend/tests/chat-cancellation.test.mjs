import assert from 'node:assert/strict'
import test from 'node:test'
import { chromium } from 'playwright'
import { createServer } from 'vite'

test('stop twice, retry immediately, and ignore late stream events', async (t) => {
  const server = await createServer({
    cacheDir: 'node_modules/.vite-browser-tests',
    server: { host: '127.0.0.1', port: 5183, strictPort: false },
  })
  t.after(() => server.close())
  await server.listen()
  const browser = await chromium.launch({ channel: process.env.PLAYWRIGHT_CHANNEL })
  t.after(() => browser.close())
  const page = await browser.newPage()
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
  await page.goto(server.resolvedUrls.local[0] + 'chat/same-chat')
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
