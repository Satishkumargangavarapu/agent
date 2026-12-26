import http from 'node:http'
import { test, expect } from '@playwright/test'

function sse(obj) {
  return `data: ${JSON.stringify(obj)}\n\n`
}

// Local mock backend so SSE streams genuinely trickle chunks over time for mid-stream C4 testing
let mockServer
const MOCK_PORT = 4199

test.beforeAll(async () => {
  await new Promise((resolve) => {
    mockServer = http.createServer((req, res) => {
      res.setHeader('Access-Control-Allow-Origin', '*')
      res.setHeader('Access-Control-Allow-Methods', 'POST, OPTIONS')
      res.setHeader('Access-Control-Allow-Headers', 'Content-Type')
      if (req.method === 'OPTIONS') {
        res.writeHead(204)
        res.end()
        return
      }
      if (req.url === '/api/chat' && req.method === 'POST') {
        let body = ''
        req.on('data', (chunk) => (body += chunk))
        req.on('end', () => {
          const parsed = JSON.parse(body || '{}')
          res.writeHead(200, {
            'Content-Type': 'text/event-stream',
            'Cache-Control': 'no-cache',
            Connection: 'keep-alive',
          })
          res.flushHeaders()

          if (parsed.message.toLowerCase().includes('stop roasting')) {
            res.write(sse({ type: 'user_saved', message_id: 301 }))
            res.write(sse({ type: 'roast_level', value: 'off' }))
            res.write(sse({ type: 'token', content: 'Got it — roasting is OFF right now.' }))
            res.write(sse({ type: 'saved', message_id: 302 }))
            res.write(sse({ type: 'done' }))
            res.end()
            return
          }

          if (parsed.message.includes('code blocks')) {
            const reply =
              '```python\ndef add(a, b):\n    return a + b\n```\n\n' +
              '```javascript\nconst sub = (a, b) => a - b;\n```\n\n' +
              '```sql\nSELECT id, name FROM users;\n```'
            res.write(sse({ type: 'user_saved', message_id: 101 }))
            res.write(sse({ type: 'token', content: reply }))
            res.write(sse({ type: 'saved', message_id: 102 }))
            res.write(sse({ type: 'done' }))
            res.end()
            return
          }

          // Slow trickle stream for C4 (1 chunk every 180ms for ~1.8s)
          res.write(sse({ type: 'user_saved', message_id: 201 }))
          let i = 0
          const timer = setInterval(() => {
            i += 1
            res.write(sse({ type: 'token', content: `CHUNK_FROM_CHAT_1_${i} ` }))
            if (i >= 10) {
              clearInterval(timer)
              res.write(sse({ type: 'saved', message_id: 202 }))
              res.write(sse({ type: 'done' }))
              res.end()
            }
          }, 180)
          req.on('aborted', () => clearInterval(timer))
          res.on('close', () => clearInterval(timer))
        })
        return
      }
      res.writeHead(404)
      res.end()
    })
    mockServer.listen(MOCK_PORT, '127.0.0.1', resolve)
  })
})

test.afterAll(async () => {
  await new Promise((resolve) => mockServer.close(resolve))
})

async function setupApiMocks(page, initialConvs, msgsByConv) {
  await page.route('**/api/models', (route) =>
    route.fulfill({
      json: { default: 'qwen2.5:3b', ollama: ['qwen2.5:3b'], cloud_enabled: false, code_exec_enabled: false },
    }),
  )
  await page.route('**/api/conversations/*/docs', (route) => route.fulfill({ json: [] }))
  await page.route('**/api/conversations/*/messages', (route) => {
    const id = route.request().url().split('/api/conversations/')[1].split('/')[0]
    route.fulfill({ json: msgsByConv[id] || [] })
  })
  await page.route('**/api/conversations*', (route) => {
    route.fulfill({ json: initialConvs })
  })
  await page.route('**/api/chat', async (route) => {
    const reqBody = route.request().postData() || '{}'
    const upstream = await fetch(`http://127.0.0.1:${MOCK_PORT}/api/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: reqBody,
    })
    const text = await upstream.text()
    await route.fulfill({ contentType: 'text/event-stream', body: text })
  })
}

test('C3: syntax-highlighted Python/JS/SQL code blocks copy raw code accurately', async ({ page }) => {
  const now = new Date().toISOString().replace('T', ' ').slice(0, 19)
  await setupApiMocks(page, [{ id: 'c1', title: 'Code Chat', created_at: now }], { c1: [] })

  await page.goto('/')
  await page.fill('textarea', 'Give Python, JS, and SQL code blocks')
  await page.click('button.send-btn')

  const copyButtons = page.locator('button.copy-code-btn')
  await expect(copyButtons).toHaveCount(3)

  // Verify highlight.js applied syntax spans inside code blocks (def & return)
  await expect(page.locator('pre code.language-python .hljs-keyword').first()).toBeVisible()
  await expect(page.locator('pre code.language-javascript .hljs-keyword').first()).toBeVisible()
  await expect(page.locator('pre code.language-sql .hljs-keyword').first()).toBeVisible()

  // Click Python Copy button -> label changes to Copied and clipboard has exact raw code
  await copyButtons.nth(0).click()
  await expect(copyButtons.nth(0)).toContainText('Copied')
  const clipPy = await page.evaluate(() => navigator.clipboard.readText())
  expect(clipPy.replace(/\r\n/g, '\n')).toBe('def add(a, b):\n    return a + b')

  // Click SQL Copy button -> clipboard has exact SQL
  await copyButtons.nth(2).click()
  const clipSql = await page.evaluate(() => navigator.clipboard.readText())
  expect(clipSql.replace(/\r\n/g, '\n')).toBe('SELECT id, name FROM users;')
})

test('C4: switching conversations mid-stream never leaks tokens into the other chat', async ({ page }) => {
  const now = new Date().toISOString().replace('T', ' ').slice(0, 19)
  const convs = [
    { id: 'chat-1', title: 'Streaming Chat', created_at: now },
    { id: 'chat-2', title: 'Clean Target Chat', created_at: now },
  ]
  const msgs = {
    'chat-1': [],
    'chat-2': [
      { id: 10, role: 'user', content: 'Say hello', sources: [] },
      { id: 11, role: 'assistant', content: 'EXACT_CHAT_2_REPLY', sources: [] },
    ],
  }

  await page.route('**/api/models', (route) =>
    route.fulfill({
      json: { default: 'qwen2.5:3b', ollama: ['qwen2.5:3b'], cloud_enabled: false, code_exec_enabled: false },
    }),
  )
  await page.route('**/api/conversations/*/docs', (route) => route.fulfill({ json: [] }))
  await page.route('**/api/conversations/*/messages', (route) => {
    const id = route.request().url().split('/api/conversations/')[1].split('/')[0]
    route.fulfill({ json: msgs[id] || [] })
  })
  await page.route('**/api/conversations*', (route) => route.fulfill({ json: convs }))

  // Point /api/chat directly at our live trickling SSE server (true chunked ReadableStream, no buffering)
  await page.addInitScript((port) => {
    const origFetch = window.fetch.bind(window)
    window.fetch = (input, init) => {
      if (typeof input === 'string' && input === '/api/chat') {
        return origFetch(`http://127.0.0.1:${port}/api/chat`, init)
      }
      return origFetch(input, init)
    }
  }, MOCK_PORT)

  await page.goto('/')
  await expect(page.locator('.conv-title', { hasText: 'Streaming Chat' })).toBeVisible()

  // Start slow streaming response in Chat 1
  await page.fill('textarea', 'Start long stream in chat 1')
  await page.click('button.send-btn')

  // Wait until streaming has genuinely started (Stop button + first chunk visible)
  await expect(page.locator('button.stop-btn')).toBeVisible()
  await expect(page.locator('.messages')).toContainText('CHUNK_FROM_CHAT_1_1')

  // Immediately switch to Chat 2 mid-stream
  await page.locator('.conv-item', { hasText: 'Clean Target Chat' }).click()

  // Stop button must disappear (stream aborted) and Chat 2 must show only its exact message
  await expect(page.locator('button.send-btn')).toBeVisible()
  await expect(page.locator('.messages')).toContainText('EXACT_CHAT_2_REPLY')

  // Wait past the remainder of Chat 1's trickle window and assert zero leaked text
  await page.waitForTimeout(1600)
  const chat2Text = await page.locator('.messages').innerText()
  expect(chat2Text).toContain('EXACT_CHAT_2_REPLY')
  expect(chat2Text).not.toContain('CHUNK_FROM_CHAT_1')
})

test('Friend Mode: neon theme toggle, roast selector, stop roasting, and Cloud privacy warning', async ({ page }) => {
  const now = new Date().toISOString().replace('T', ' ').slice(0, 19)
  const convState = { id: 'f1', title: 'Friend Chat', friend_mode: false, roast_level: 'gentle', created_at: now }
  const settingsCalls = []
  const chatPayloads = []

  await page.route('**/api/models', (route) =>
    route.fulfill({
      json: {
        default: 'qwen2.5:3b',
        ollama: ['qwen2.5:3b'],
        cloud_enabled: true,
        cloud_model: 'gpt-demo',
        code_exec_enabled: false,
      },
    }),
  )
  await page.route('**/api/conversations*', (route) => route.fulfill({ json: [convState] }))
  await page.route('**/api/conversations/*/docs', (route) => route.fulfill({ json: [] }))
  await page.route('**/api/conversations/*/messages', (route) => route.fulfill({ json: [] }))
  await page.route('**/api/conversations/*/settings', async (route) => {
    const body = JSON.parse(route.request().postData() || '{}')
    settingsCalls.push(body)
    Object.assign(convState, body)
    await route.fulfill({ json: convState })
  })
  await page.route('**/api/chat', async (route) => {
    const raw = route.request().postData() || '{}'
    chatPayloads.push(JSON.parse(raw))
    const upstream = await fetch(`http://127.0.0.1:${MOCK_PORT}/api/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: raw,
    })
    const text = await upstream.text()
    await route.fulfill({ contentType: 'text/event-stream', body: text })
  })

  await page.goto('/')
  const layout = page.locator('.layout')
  const toggle = page.getByTestId('friend-mode-toggle')
  const roastSelect = page.getByTestId('roast-level-select')

  // Default: neon theme OFF, roast selector hidden
  await expect(layout).not.toHaveClass(/friend-mode/)
  await expect(roastSelect).toHaveCount(0)

  // Turn Friend Mode ON -> neon class applied, default roast = gentle, PATCH sent
  await toggle.click()
  await expect(layout).toHaveClass(/friend-mode/)
  await expect(roastSelect).toHaveValue('gentle')
  expect(settingsCalls).toContainEqual({ friend_mode: true })

  // Change roast level to savage -> PATCH sent
  await roastSelect.selectOption('savage')
  await expect(roastSelect).toHaveValue('savage')
  expect(settingsCalls).toContainEqual({ roast_level: 'savage' })

  // Send "stop roasting" -> request omits roast_level, SSE flips selector immediately to off
  await page.fill('textarea', 'stop roasting')
  await page.click('button.send-btn')
  await expect(roastSelect).toHaveValue('off')
  await expect(page.locator('.messages')).toContainText('roasting is OFF')
  expect(chatPayloads[0].friend_mode).toBe(true)
  expect(chatPayloads[0]).not.toHaveProperty('roast_level')

  // Switch to Cloud model -> privacy warning banner shown and send waits for confirmation
  await page.locator('button', { hasText: /^Local$/ }).click()
  await expect(page.getByTestId('cloud-friend-warning')).toBeVisible()
  await page.fill('textarea', 'feeling anxious today')
  await page.click('button.send-btn')
  expect(chatPayloads).toHaveLength(1)
  await expect(page.locator('button', { hasText: 'Send to Cloud anyway' })).toBeVisible()

  // Turn Friend Mode OFF -> neon theme removed & selector hidden
  await toggle.click()
  await expect(layout).not.toHaveClass(/friend-mode/)
  await expect(roastSelect).toHaveCount(0)
})
