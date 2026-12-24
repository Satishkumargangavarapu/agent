import { useEffect, useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import { Bot, Check, Copy, FileUp, Globe, Plus, Send, Square, Trash2, Wrench } from 'lucide-react'

function CodeBlock({ children, className }) {
  const [copied, setCopied] = useState(false)
  const text = String(children).replace(/\n$/, '')
  const isBlock = Boolean(className) || text.includes('\n')

  if (!isBlock) {
    return <code className={className}>{children}</code>
  }

  function copy() {
    navigator.clipboard?.writeText(text)
    setCopied(true)
    setTimeout(() => setCopied(false), 1500)
  }

  return (
    <div className="code-block-wrap">
      <button className="copy-code-btn" onClick={copy} type="button">
        {copied ? <Check size={12} /> : <Copy size={12} />} {copied ? 'Copied' : 'Copy'}
      </button>
      <pre>
        <code className={className}>{text}</code>
      </pre>
    </div>
  )
}

export default function App() {
  const [conversations, setConversations] = useState([])
  const [activeId, setActiveId] = useState(null)
  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const [models, setModels] = useState(['qwen2.5:3b'])
  const [selectedModel, setSelectedModel] = useState('qwen2.5:3b')
  const [useTools, setUseTools] = useState(true)
  const [forceWeb, setForceWeb] = useState(false)
  const [streaming, setStreaming] = useState(false)
  const [uploadStatus, setUploadStatus] = useState('')
  const bottomRef = useRef(null)
  const fileInputRef = useRef(null)
  const abortRef = useRef(null)

  useEffect(() => {
    fetch('/api/models')
      .then((r) => r.json())
      .then((data) => {
        if (data.ollama?.length) {
          setModels(data.ollama)
          setSelectedModel(data.default || data.ollama[0])
        }
      })
      .catch(() => {})

    loadConversations()
  }, [])

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  async function loadConversations() {
    const res = await fetch('/api/conversations')
    const data = await res.json()
    setConversations(data)
    if (data.length > 0 && !activeId) {
      selectConversation(data[0].id)
    }
  }

  async function createNewChat() {
    const res = await fetch('/api/conversations', { method: 'POST' })
    const conv = await res.json()
    setConversations((prev) => [conv, ...prev])
    setActiveId(conv.id)
    setMessages([])
  }

  async function selectConversation(id) {
    setActiveId(id)
    const res = await fetch(`/api/conversations/${id}/messages`)
    const data = await res.json()
    setMessages(data)
  }

  async function removeConversation(e, id) {
    e.stopPropagation()
    await fetch(`/api/conversations/${id}`, { method: 'DELETE' })
    setConversations((prev) => prev.filter((c) => c.id !== id))
    if (activeId === id) {
      setActiveId(null)
      setMessages([])
    }
  }

  async function handleUpload(e) {
    const file = e.target.files?.[0]
    if (!file) return
    setUploadStatus(`Indexing ${file.name}...`)
    const form = new FormData()
    form.append('file', file)
    try {
      const res = await fetch('/api/upload', { method: 'POST', body: form })
      const data = await res.json()
      setUploadStatus(`Indexed ${data.chunks_indexed} chunks from ${data.filename}`)
    } catch {
      setUploadStatus('Upload failed')
    }
    e.target.value = ''
  }

  function stopStreaming() {
    abortRef.current?.abort()
    setStreaming(false)
  }

  async function sendMessage(overrideText) {
    const text = (overrideText ?? input).trim()
    if (!text || streaming) return

    let convId = activeId
    if (!convId) {
      const res = await fetch('/api/conversations', { method: 'POST' })
      const conv = await res.json()
      convId = conv.id
      setConversations((prev) => [conv, ...prev])
      setActiveId(convId)
    }

    if (!overrideText) setInput('')
    setStreaming(true)
    setMessages((prev) => [
      ...prev,
      { role: 'user', content: text },
      { role: 'assistant', content: '', tools: [] },
    ])

    const controller = new AbortController()
    abortRef.current = controller

    try {
      const res = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: controller.signal,
        body: JSON.stringify({
          conversation_id: convId,
          message: text,
          model: selectedModel,
          provider: 'ollama',
          use_tools: useTools,
          force_web_search: forceWeb,
        }),
      })

      const reader = res.body.getReader()
      const decoder = new TextDecoder()
      let buffer = ''

      while (true) {
        const { done, value } = await reader.read()
        if (done) break
        buffer += decoder.decode(value, { stream: true })
        const parts = buffer.split('\n\n')
        buffer = parts.pop() || ''

        for (const part of parts) {
          if (!part.startsWith('data: ')) continue
          const evt = JSON.parse(part.slice(6))
          setMessages((prev) => {
            const next = [...prev]
            const last = { ...next[next.length - 1] }
            if (evt.type === 'token') {
              last.content += evt.content
            } else if (evt.type === 'tool_call') {
              last.tools = [...(last.tools || []), { tool: evt.tool, input: evt.input, output: '' }]
            } else if (evt.type === 'tool_result') {
              const tools = [...(last.tools || [])]
              if (tools.length) tools[tools.length - 1].output = evt.output
              last.tools = tools
            } else if (evt.type === 'error') {
              last.content += `\n\n**Error:** ${evt.content}`
            }
            next[next.length - 1] = last
            return next
          })
        }
      }
      loadConversations()
    } catch (err) {
      if (err.name !== 'AbortError') {
        setMessages((prev) => {
          const next = [...prev]
          const last = { ...next[next.length - 1] }
          last.content += `\n\n**Error:** Could not reach backend.`
          next[next.length - 1] = last
          return next
        })
      }
    } finally {
      setStreaming(false)
    }
  }

  return (
    <div className="layout">
      <aside className="sidebar">
        <button className="new-chat-btn" onClick={createNewChat}>
          <Plus size={16} /> New Chat
        </button>
        <div className="conv-list">
          {conversations.map((c) => (
            <div
              key={c.id}
              className={`conv-item ${c.id === activeId ? 'active' : ''}`}
              onClick={() => selectConversation(c.id)}
            >
              <span className="conv-title">{c.title}</span>
              <button className="icon-btn" onClick={(e) => removeConversation(e, c.id)}>
                <Trash2 size={14} />
              </button>
            </div>
          ))}
        </div>
        {uploadStatus && <div style={{ fontSize: 12, color: '#8b949e' }}>{uploadStatus}</div>}
      </aside>

      <main className="main">
        <header className="topbar">
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontWeight: 600 }}>
            <Bot size={18} /> Local AI Agent
          </div>
          <div className="controls">
            <select value={selectedModel} onChange={(e) => setSelectedModel(e.target.value)}>
              {models.map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </select>
            <button
              className={`pill-btn ${useTools ? 'active' : ''}`}
              onClick={() => setUseTools((v) => !v)}
              title="Enable Web Search, Python Runner, and Document Search"
            >
              <Wrench size={13} style={{ marginRight: 4, verticalAlign: 'middle' }} />
              Tools: {useTools ? 'ON' : 'OFF'}
            </button>
            <button
              className={`pill-btn ${forceWeb ? 'active' : ''}`}
              onClick={() => setForceWeb((v) => !v)}
              title="Force live web search on every message"
            >
              <Globe size={13} style={{ marginRight: 4, verticalAlign: 'middle' }} />
              Web: {forceWeb ? 'ALWAYS' : 'AUTO'}
            </button>
            <button className="pill-btn" onClick={() => fileInputRef.current?.click()}>
              <FileUp size={13} style={{ marginRight: 4, verticalAlign: 'middle' }} />
              Upload Doc
            </button>
            <input
              ref={fileInputRef}
              type="file"
              accept=".txt,.md,.pdf"
              hidden
              onChange={handleUpload}
            />
          </div>
        </header>

        <section className="messages">
          {messages.length === 0 && (
            <div style={{ color: '#8b949e', textAlign: 'center', marginTop: 70 }}>
              <h2>Ask anything</h2>
              <p style={{ marginTop: 8 }}>
                Powered by Ollama ({selectedModel}) with Live Web Search, Code Generation, and RAG.
              </p>
              <div className="starter-grid">
                <button className="starter-chip" onClick={() => sendMessage('What is the current USD to INR rate?')}>
                  What is the current USD to INR rate?
                </button>
                <button className="starter-chip" onClick={() => sendMessage('Write a Python function for binary search')}>
                  Write a Python function for binary search
                </button>
                <button className="starter-chip" onClick={() => sendMessage('Search latest AI news today')}>
                  Search latest AI news today
                </button>
              </div>
            </div>
          )}

          {messages.map((m, idx) => (
            <div key={idx} className={`msg ${m.role}`}>
              {m.tools?.map((t, ti) => (
                <div key={ti} className="tool-box">
                  <strong>Tool: {t.tool}</strong> — <code>{t.input}</code>
                  {t.output ? (
                    <div style={{ marginTop: 4 }}>{t.output.slice(0, 220)}...</div>
                  ) : (
                    <div style={{ marginTop: 4 }}>Searching...</div>
                  )}
                </div>
              ))}
              <div className="bubble">
                <ReactMarkdown components={{ code: CodeBlock }}>
                  {m.content || (streaming && idx === messages.length - 1 ? 'Thinking...' : '')}
                </ReactMarkdown>
              </div>
            </div>
          ))}
          <div ref={bottomRef} />
        </section>

        <div className="composer">
          <textarea
            rows={1}
            placeholder="Message your AI agent... (Enter to send, Shift+Enter for newline)"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault()
                sendMessage()
              }
            }}
          />
          {streaming ? (
            <button className="stop-btn" onClick={stopStreaming}>
              <Square size={14} /> Stop
            </button>
          ) : (
            <button className="send-btn" onClick={() => sendMessage()} disabled={!input.trim()}>
              <Send size={15} /> Send
            </button>
          )}
        </div>
      </main>
    </div>
  )
}
