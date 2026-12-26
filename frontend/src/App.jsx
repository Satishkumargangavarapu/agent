import { useEffect, useMemo, useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import remarkMath from 'remark-math'
import rehypeKatex from 'rehype-katex'
import rehypeHighlight from 'rehype-highlight'
import 'katex/dist/katex.min.css'
import 'highlight.js/styles/github-dark.css'
import {
  Bot,
  Check,
  Cloud,
  Copy,
  ExternalLink,
  FileText,
  FileUp,
  Globe,
  HeartHandshake,
  Pencil,
  Play,
  Plus,
  RotateCcw,
  Search,
  Send,
  Square,
  Trash2,
  Wrench,
  X,
} from 'lucide-react'

const MAX_MESSAGE_CHARS = 3000
const MAX_MESSAGE_TOKENS = 850

function estimateTokens(text) {
  if (!text) return 0
  let nonAscii = 0
  for (let i = 0; i < text.length; i++) {
    if (text.charCodeAt(i) > 127) nonAscii++
  }
  const ascii = text.length - nonAscii
  return Math.max(1, Math.floor(ascii * 0.28 + nonAscii * 1.7 + 0.99))
}

function extractText(node) {
  if (typeof node === 'string' || typeof node === 'number') return String(node)
  if (Array.isArray(node)) return node.map(extractText).join('')
  if (node && typeof node === 'object' && node.props?.children) return extractText(node.props.children)
  return ''
}

function PreBlock({ children }) {
  const [copied, setCopied] = useState(false)
  const rawCode = extractText(children).replace(/\n$/, '')

  function copy() {
    navigator.clipboard?.writeText(rawCode)
    setCopied(true)
    setTimeout(() => setCopied(false), 1500)
  }

  return (
    <div className="code-block-wrap">
      <button className="copy-code-btn" onClick={copy} type="button">
        {copied ? <Check size={12} /> : <Copy size={12} />} {copied ? 'Copied' : 'Copy'}
      </button>
      <pre>{children}</pre>
    </div>
  )
}

function groupConversationsByDate(convs) {
  const now = new Date()
  const startToday = new Date(now.getFullYear(), now.getMonth(), now.getDate())
  const startYesterday = new Date(startToday.getTime() - 86400000)
  const startWeek = new Date(startToday.getTime() - 7 * 86400000)

  const groups = { Today: [], Yesterday: [], 'Previous 7 Days': [], Older: [] }
  for (const c of convs) {
    const rawDate = c.created_at ? new Date(c.created_at.replace(' ', 'T') + 'Z') : now
    if (rawDate >= startToday) groups.Today.push(c)
    else if (rawDate >= startYesterday) groups.Yesterday.push(c)
    else if (rawDate >= startWeek) groups['Previous 7 Days'].push(c)
    else groups.Older.push(c)
  }
  return Object.entries(groups).filter(([, items]) => items.length > 0)
}

export default function App() {
  const [conversations, setConversations] = useState([])
  const [searchQuery, setSearchQuery] = useState('')
  const [renamingId, setRenamingId] = useState(null)
  const [renameDraft, setRenameDraft] = useState('')
  const [activeId, setActiveId] = useState(null)
  const [messages, setMessages] = useState([])
  const [chatDocs, setChatDocs] = useState([])
  const [input, setInput] = useState('')
  const [editingIdx, setEditingIdx] = useState(null)
  const [editDraft, setEditDraft] = useState('')

  const [models, setModels] = useState(['qwen2.5:3b'])
  const [selectedModel, setSelectedModel] = useState('qwen2.5:3b')
  const [provider, setProvider] = useState('ollama')
  const [cloudEnabled, setCloudEnabled] = useState(false)
  const [cloudModel, setCloudModel] = useState('')

  const [useTools, setUseTools] = useState(true)
  const [forceWeb, setForceWeb] = useState(false)
  const [friendMode, setFriendMode] = useState(false)
  const [roastLevel, setRoastLevel] = useState('gentle')
  const [cloudWarnConfirmed, setCloudWarnConfirmed] = useState(false)
  const [pendingCloudSend, setPendingCloudSend] = useState(null)
  const [streaming, setStreaming] = useState(false)
  const [uploadStatus, setUploadStatus] = useState('')
  const [dragActive, setDragActive] = useState(false)
  const [inputError, setInputError] = useState('')

  const estTokens = useMemo(() => estimateTokens(input), [input])
  const overLimit = input.length > MAX_MESSAGE_CHARS || estTokens > MAX_MESSAGE_TOKENS

  const bottomRef = useRef(null)
  const fileInputRef = useRef(null)
  const abortRef = useRef(null)
  const activeIdRef = useRef(null)

  useEffect(() => {
    activeIdRef.current = activeId
  }, [activeId])

  const groupedConvs = useMemo(() => groupConversationsByDate(conversations), [conversations])

  useEffect(() => {
    fetch('/api/models')
      .then((r) => r.json())
      .then((data) => {
        if (data.ollama?.length) {
          setModels(data.ollama)
          setSelectedModel(data.default || data.ollama[0])
        }
        setCloudEnabled(Boolean(data.cloud_enabled))
        setCloudModel(data.cloud_model || '')
      })
      .catch(() => {})
    loadConversations('')
  }, [])

  useEffect(() => {
    const timer = setTimeout(() => loadConversations(searchQuery), searchQuery ? 200 : 0)
    return () => clearTimeout(timer)
  }, [searchQuery])

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  async function loadConversations(q = '') {
    const url = q.trim() ? `/api/conversations?q=${encodeURIComponent(q.trim())}` : '/api/conversations'
    const res = await fetch(url)
    const data = await res.json()
    setConversations(data)
    if (!q.trim() && data.length > 0 && !activeIdRef.current) {
      selectConversation(data[0].id, data)
    }
  }

  async function loadChatDocs(id) {
    if (!id) {
      setChatDocs([])
      return
    }
    try {
      const res = await fetch(`/api/conversations/${id}/docs`)
      setChatDocs(await res.json())
    } catch {
      setChatDocs([])
    }
  }

  async function createNewChat() {
    abortRef.current?.abort()
    abortRef.current = null
    setStreaming(false)
    const res = await fetch('/api/conversations', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ friend_mode: friendMode, roast_level: roastLevel }),
    })
    const conv = await res.json()
    activeIdRef.current = conv.id
    setConversations((prev) => [conv, ...prev])
    setActiveId(conv.id)
    setMessages([])
    setChatDocs([])
    setEditingIdx(null)
    return conv.id
  }

  async function selectConversation(id, convList = null) {
    if (activeIdRef.current !== id && abortRef.current) {
      abortRef.current.abort()
      abortRef.current = null
      setStreaming(false)
    }
    activeIdRef.current = id
    setActiveId(id)
    setEditingIdx(null)
    setPendingCloudSend(null)
    const sourceList = convList || conversations
    const conv = sourceList.find((c) => c.id === id)
    if (conv) {
      setFriendMode(Boolean(conv.friend_mode))
      setRoastLevel(conv.roast_level || 'gentle')
    }
    const res = await fetch(`/api/conversations/${id}/messages`)
    const data = await res.json()
    if (activeIdRef.current !== id) return
    setMessages(data)
    loadChatDocs(id)
  }

  async function toggleFriendMode() {
    const next = !friendMode
    setFriendMode(next)
    setCloudWarnConfirmed(false)
    setPendingCloudSend(null)
    if (!activeId) return
    try {
      const res = await fetch(`/api/conversations/${activeId}/settings`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ friend_mode: next }),
      })
      if (res.ok) {
        const updated = await res.json()
        setConversations((prev) => prev.map((c) => (c.id === activeId ? { ...c, ...updated } : c)))
      }
    } catch {
      // Keep local toggle responsive
    }
  }

  async function changeRoastLevel(level) {
    setRoastLevel(level)
    if (!activeId) return
    try {
      const res = await fetch(`/api/conversations/${activeId}/settings`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ roast_level: level }),
      })
      if (res.ok) {
        const updated = await res.json()
        setConversations((prev) => prev.map((c) => (c.id === activeId ? { ...c, ...updated } : c)))
      }
    } catch {
      // Keep local selection responsive
    }
  }

  async function startRename(e, conv) {
    e.stopPropagation()
    setRenamingId(conv.id)
    setRenameDraft(conv.title)
  }

  async function commitRename(id) {
    const title = renameDraft.trim()
    setRenamingId(null)
    if (!title) return
    await fetch(`/api/conversations/${id}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title }),
    })
    setConversations((prev) => prev.map((c) => (c.id === id ? { ...c, title } : c)))
  }

  async function removeConversation(e, id) {
    e.stopPropagation()
    if (activeIdRef.current === id && abortRef.current) {
      abortRef.current.abort()
      abortRef.current = null
      setStreaming(false)
    }
    await fetch(`/api/conversations/${id}`, { method: 'DELETE' })
    setConversations((prev) => prev.filter((c) => c.id !== id))
    if (activeId === id) {
      activeIdRef.current = null
      setActiveId(null)
      setMessages([])
      setChatDocs([])
    }
  }

  async function uploadFile(file) {
    if (!file) return
    let convId = activeId
    if (!convId) convId = await createNewChat()
    setUploadStatus(`Indexing ${file.name}...`)
    const form = new FormData()
    form.append('file', file)
    form.append('conversation_id', convId)
    try {
      const res = await fetch('/api/upload', { method: 'POST', body: form })
      if (!res.ok) throw new Error('Upload failed')
      const data = await res.json()
      setUploadStatus(`Indexed ${data.chunks_indexed} chunks from ${data.filename}`)
      loadChatDocs(convId)
    } catch {
      setUploadStatus(`Failed to index ${file.name}`)
    }
  }

  function handleDrop(e) {
    e.preventDefault()
    setDragActive(false)
    const file = e.dataTransfer?.files?.[0]
    if (file) uploadFile(file)
  }

  function stopStreaming() {
    abortRef.current?.abort()
    setStreaming(false)
  }

  async function approveAndRunCode(msgIdx, code) {
    setMessages((prev) =>
      prev.map((m, i) => (i === msgIdx ? { ...m, approvalRunning: true, approvalResult: '' } : m)),
    )
    try {
      const res = await fetch('/api/tools/run_python', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ code }),
      })
      const data = await res.json()
      setMessages((prev) =>
        prev.map((m, i) =>
          i === msgIdx ? { ...m, approvalRunning: false, approvalResult: data.output || '(no output)' } : m,
        ),
      )
    } catch {
      setMessages((prev) =>
        prev.map((m, i) =>
          i === msgIdx ? { ...m, approvalRunning: false, approvalResult: 'Execution request failed.' } : m,
        ),
      )
    }
  }

  async function sendMessage(overrideText, baseMessages = null, bypassCloudWarn = false) {
    const text = (overrideText ?? input).trim()
    if (!text || streaming) return

    const msgTokens = estimateTokens(text)
    if (text.length > MAX_MESSAGE_CHARS || msgTokens > MAX_MESSAGE_TOKENS) {
      setInputError(
        `Message too long (~${msgTokens} tokens / ${text.length} chars). Limit is ${MAX_MESSAGE_TOKENS} tokens (up to 3,000 English chars, or about 500 Telugu/Indic chars).`,
      )
      return
    }
    setInputError('')

    if (friendMode && provider === 'cloud' && cloudEnabled && !cloudWarnConfirmed && !bypassCloudWarn) {
      setPendingCloudSend({ text, baseMessages })
      return
    }
    setPendingCloudSend(null)

    let convId = activeId
    if (!convId) convId = await createNewChat()

    if (!overrideText) setInput('')
    setEditingIdx(null)
    setStreaming(true)

    const initial = baseMessages ?? messages
    setMessages([
      ...initial,
      { role: 'user', content: text },
      { role: 'assistant', content: '', tools: [], sources: [] },
    ])

    const controller = new AbortController()
    abortRef.current = controller
    const activeModel = provider === 'cloud' && cloudEnabled ? cloudModel : selectedModel

    try {
      const res = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: controller.signal,
        body: JSON.stringify({
          conversation_id: convId,
          message: text,
          model: activeModel,
          provider,
          use_tools: useTools,
          force_web_search: forceWeb,
          friend_mode: friendMode,
        }),
      })

      if (!res.ok) {
        let detail = `Request failed (${res.status}).`
        try {
          const errBody = await res.json()
          if (typeof errBody.detail === 'string') {
            detail = errBody.detail
          } else if (Array.isArray(errBody.detail) && errBody.detail[0]?.msg) {
            detail = errBody.detail[0].msg
          }
        } catch {
          // Keep generic HTTP error
        }
        if (activeIdRef.current === convId) {
          setInputError(detail)
          setMessages((prev) => {
            if (prev.length === 0) return prev
            const next = [...prev]
            const last = { ...next[next.length - 1] }
            last.content = `**Error:** ${detail}`
            next[next.length - 1] = last
            return next
          })
        }
        return
      }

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
          if (activeIdRef.current !== convId) return
          const evt = JSON.parse(part.slice(6))
          if (evt.type === 'roast_level' && evt.value) {
            setRoastLevel(evt.value)
            setConversations((prev) =>
              prev.map((c) => (c.id === convId ? { ...c, roast_level: evt.value } : c)),
            )
            continue
          }
          setMessages((prev) => {
            if (activeIdRef.current !== convId || prev.length === 0) return prev
            const next = [...prev]
            const lastIdx = next.length - 1
            const last = { ...next[lastIdx] }
            if (evt.type === 'user_saved' && next.length >= 2) {
              next[next.length - 2] = { ...next[next.length - 2], id: evt.message_id }
            } else if (evt.type === 'saved') {
              last.id = evt.message_id
            } else if (evt.type === 'token') {
              last.content += evt.content
            } else if (evt.type === 'sources') {
              last.sources = evt.sources || []
            } else if (evt.type === 'approval_required') {
              last.approval = { tool: evt.tool, input: evt.input }
            } else if (evt.type === 'tool_call') {
              last.tools = [...(last.tools || []), { tool: evt.tool, input: evt.input, output: '' }]
            } else if (evt.type === 'tool_result') {
              const tools = [...(last.tools || [])]
              if (tools.length) tools[tools.length - 1].output = evt.output
              last.tools = tools
            } else if (evt.type === 'error') {
              last.content += `\n\n**Error:** ${evt.content}`
            }
            next[lastIdx] = last
            return next
          })
        }
      }
      loadConversations(searchQuery)
    } catch (err) {
      if (err.name !== 'AbortError' && activeIdRef.current === convId) {
        setMessages((prev) => {
          if (prev.length === 0) return prev
          const next = [...prev]
          const last = { ...next[next.length - 1] }
          last.content += `\n\n**Error:** Could not reach backend.`
          next[next.length - 1] = last
          return next
        })
      }
    } finally {
      if (abortRef.current === controller) {
        abortRef.current = null
        setStreaming(false)
      }
    }
  }

  async function saveEditAndResend(idx) {
    const newText = editDraft.trim()
    const target = messages[idx]
    if (!newText || !activeId) return
    if (target.id) {
      await fetch(`/api/conversations/${activeId}/truncate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ from_message_id: target.id }),
      })
    }
    const kept = messages.slice(0, idx)
    await sendMessage(newText, kept)
  }

  async function regenerateFrom(idx) {
    let userIdx = idx - 1
    while (userIdx >= 0 && messages[userIdx].role !== 'user') userIdx--
    if (userIdx < 0 || !activeId) return
    const userMsg = messages[userIdx]
    if (userMsg.id) {
      await fetch(`/api/conversations/${activeId}/truncate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ from_message_id: userMsg.id }),
      })
    }
    const kept = messages.slice(0, userIdx)
    await sendMessage(userMsg.content, kept)
  }

  return (
    <div
      className={`layout ${friendMode ? 'friend-mode' : ''}`}
      onDragOver={(e) => {
        e.preventDefault()
        setDragActive(true)
      }}
      onDragLeave={() => setDragActive(false)}
      onDrop={handleDrop}
    >
      {dragActive && (
        <div className="drop-overlay">
          <FileUp size={36} />
          <div>Drop PDF, DOCX, CSV, or TXT to attach to this chat</div>
        </div>
      )}

      <aside className="sidebar">
        <button className="new-chat-btn" onClick={createNewChat}>
          <Plus size={16} /> New Chat
        </button>

        <div className="search-box">
          <Search size={13} />
          <input
            placeholder="Search chats..."
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
          />
          {searchQuery && (
            <button className="icon-btn" onClick={() => setSearchQuery('')}>
              <X size={12} />
            </button>
          )}
        </div>

        <div className="conv-list">
          {groupedConvs.map(([group, items]) => (
            <div key={group} className="conv-group">
              <div className="conv-group-label">{group}</div>
              {items.map((c) => (
                <div
                  key={c.id}
                  className={`conv-item ${c.id === activeId ? 'active' : ''}`}
                  onClick={() => selectConversation(c.id)}
                >
                  {renamingId === c.id ? (
                    <input
                      autoFocus
                      className="rename-input"
                      value={renameDraft}
                      onClick={(e) => e.stopPropagation()}
                      onChange={(e) => setRenameDraft(e.target.value)}
                      onBlur={() => commitRename(c.id)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter') commitRename(c.id)
                        if (e.key === 'Escape') setRenamingId(null)
                      }}
                    />
                  ) : (
                    <span className="conv-title">{c.title}</span>
                  )}
                  <div className="conv-actions">
                    <button className="icon-btn" onClick={(e) => startRename(e, c)} title="Rename">
                      <Pencil size={12} />
                    </button>
                    <button className="icon-btn" onClick={(e) => removeConversation(e, c.id)} title="Delete">
                      <Trash2 size={12} />
                    </button>
                  </div>
                </div>
              ))}
            </div>
          ))}
        </div>

        {chatDocs.length > 0 && (
          <div className="docs-panel">
            <div className="conv-group-label">Chat Documents</div>
            {chatDocs.map((d) => (
              <div key={d.source} className="doc-chip">
                <FileText size={12} /> <span>{d.source}</span>
              </div>
            ))}
          </div>
        )}
        {uploadStatus && <div className="upload-status">{uploadStatus}</div>}
      </aside>

      <main className="main">
        <header className="topbar">
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontWeight: 600 }}>
            <Bot size={18} /> Divya Srii
            {friendMode && <span className="friend-badge">Friend Mode</span>}
          </div>
          <div className="controls">
            <button
              className={`pill-btn friend-btn ${friendMode ? 'active' : ''}`}
              onClick={toggleFriendMode}
              data-testid="friend-mode-toggle"
              title="Toggle warm, honest Friend Mode with soft neon theme"
            >
              <HeartHandshake size={13} style={{ marginRight: 4, verticalAlign: 'middle' }} />
              Friend: {friendMode ? 'ON' : 'OFF'}
            </button>

            {friendMode && (
              <select
                aria-label="Roast level"
                data-testid="roast-level-select"
                value={roastLevel}
                onChange={(e) => changeRoastLevel(e.target.value)}
                title="Roast level (automatically turns off on distress or 'stop roasting')"
              >
                <option value="off">Roast: Off</option>
                <option value="gentle">Roast: Gentle</option>
                <option value="savage">Roast: Savage</option>
              </select>
            )}

            <button
              className={`pill-btn ${provider === 'cloud' ? 'active' : ''}`}
              disabled={!cloudEnabled}
              onClick={() => {
                setProvider((p) => (p === 'ollama' ? 'cloud' : 'ollama'))
                setCloudWarnConfirmed(false)
                setPendingCloudSend(null)
              }}
              title={
                cloudEnabled
                  ? `Switch between Local Ollama and Cloud (${cloudModel})`
                  : 'Set CLOUD_API_BASE, CLOUD_API_KEY, and CLOUD_MODEL to enable Cloud mode'
              }
            >
              <Cloud size={13} style={{ marginRight: 4, verticalAlign: 'middle' }} />
              {provider === 'cloud' ? `Cloud` : 'Local'}
            </button>

            {provider === 'ollama' && (
              <select value={selectedModel} onChange={(e) => setSelectedModel(e.target.value)}>
                {models.map((m) => (
                  <option key={m} value={m}>
                    {m}
                  </option>
                ))}
              </select>
            )}

            <button
              className={`pill-btn ${useTools ? 'active' : ''}`}
              onClick={() => setUseTools((v) => !v)}
              title="Enable Web Search, Python Sandbox, and Per-Chat RAG"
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
              Upload
            </button>
            <input
              ref={fileInputRef}
              type="file"
              accept=".txt,.md,.pdf,.docx,.csv"
              hidden
              onChange={(e) => {
                uploadFile(e.target.files?.[0])
                e.target.value = ''
              }}
            />
          </div>
        </header>

        <section className="messages">
          {messages.length === 0 && (
            <div style={{ color: '#8b949e', textAlign: 'center', marginTop: 64 }}>
              <h2>Ask Divya Srii anything</h2>
              <p style={{ marginTop: 8 }}>
                Drop PDF, DOCX, CSV, or TXT files anywhere • Supports LaTeX math &amp; syntax-highlighted code.
              </p>
              <div className="starter-grid">
                <button className="starter-chip" onClick={() => sendMessage('What is the current USD to INR rate?')}>
                  What is the current USD to INR rate?
                </button>
                <button className="starter-chip" onClick={() => sendMessage('Explain the quadratic formula with LaTeX')}>
                  Explain the quadratic formula with LaTeX
                </button>
                <button className="starter-chip" onClick={() => sendMessage('Write a Python binary search function')}>
                  Write a Python binary search function
                </button>
              </div>
            </div>
          )}

          {messages.map((m, idx) => (
            <div key={m.id || idx} className={`msg ${m.role}`}>
              {m.tools?.map((t, ti) => (
                <div key={ti} className="tool-box">
                  <strong>Tool: {t.tool}</strong> — <code>{t.input}</code>
                  {t.output ? (
                    <div style={{ marginTop: 4 }}>{t.output.slice(0, 220)}</div>
                  ) : (
                    <div style={{ marginTop: 4 }}>Running...</div>
                  )}
                </div>
              ))}

              {editingIdx === idx ? (
                <div className="edit-box">
                  <textarea value={editDraft} onChange={(e) => setEditDraft(e.target.value)} rows={2} />
                  <div className="edit-actions">
                    <button className="pill-btn active" onClick={() => saveEditAndResend(idx)}>
                      Save &amp; Resend
                    </button>
                    <button className="pill-btn" onClick={() => setEditingIdx(null)}>
                      Cancel
                    </button>
                  </div>
                </div>
              ) : (
                <div className="bubble">
                  <ReactMarkdown
                    remarkPlugins={[remarkGfm, remarkMath]}
                    rehypePlugins={[rehypeKatex, rehypeHighlight]}
                    components={{ pre: PreBlock }}
                  >
                    {m.content || (streaming && idx === messages.length - 1 ? 'Thinking...' : '')}
                  </ReactMarkdown>

                  {m.approval && (
                    <div className="approval-box">
                      <button
                        className="pill-btn active"
                        disabled={m.approvalRunning}
                        onClick={() => approveAndRunCode(idx, m.approval.input)}
                      >
                        <Play size={12} style={{ marginRight: 4, verticalAlign: 'middle' }} />
                        {m.approvalRunning ? 'Running...' : 'Run Code in Sandbox'}
                      </button>
                      {m.approvalResult && <pre className="approval-output">{m.approvalResult}</pre>}
                    </div>
                  )}

                  {m.sources?.length > 0 && (
                    <div className="sources-row">
                      {m.sources.map((s, si) => (
                        <a
                          key={si}
                          className="source-chip"
                          href={s.url}
                          target="_blank"
                          rel="noreferrer"
                          title={s.title}
                        >
                          <ExternalLink size={11} /> {s.domain || s.title}
                        </a>
                      ))}
                    </div>
                  )}
                </div>
              )}

              <div className="msg-actions">
                {m.role === 'user' && !streaming && (
                  <button
                    className="icon-btn"
                    title="Edit message"
                    onClick={() => {
                      setEditingIdx(idx)
                      setEditDraft(m.content)
                    }}
                  >
                    <Pencil size={13} /> Edit
                  </button>
                )}
                {m.role === 'assistant' && !streaming && idx === messages.length - 1 && (
                  <button className="icon-btn" title="Regenerate answer" onClick={() => regenerateFrom(idx)}>
                    <RotateCcw size={13} /> Regenerate
                  </button>
                )}
              </div>
            </div>
          ))}
          <div ref={bottomRef} />
        </section>

        <div className="composer-wrap">
          {friendMode && provider === 'cloud' && cloudEnabled && (
            <div className="cloud-warning-banner" data-testid="cloud-friend-warning">
              <span>
                <strong>Privacy notice:</strong> Friend Mode is using the Cloud model (<code>{cloudModel}</code>). Personal or emotional chats will leave your device.
              </span>
              {pendingCloudSend ? (
                <div className="cloud-warning-actions">
                  <button
                    className="pill-btn"
                    onClick={() => {
                      const pending = pendingCloudSend
                      setCloudWarnConfirmed(true)
                      setPendingCloudSend(null)
                      sendMessage(pending.text, pending.baseMessages, true)
                    }}
                  >
                    Send to Cloud anyway
                  </button>
                  <button
                    className="pill-btn"
                    onClick={() => {
                      setProvider('ollama')
                      setPendingCloudSend(null)
                    }}
                  >
                    Switch to Local
                  </button>
                </div>
              ) : null}
            </div>
          )}
          {inputError && <div className="input-error">{inputError}</div>}
          <div className="composer">
            <textarea
              rows={1}
              placeholder="Message Divya Srii... (Enter to send, Shift+Enter for newline)"
              value={input}
              onChange={(e) => {
                setInput(e.target.value)
                if (inputError) setInputError('')
              }}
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
              <button
                className="send-btn"
                onClick={() => sendMessage()}
                disabled={!input.trim() || overLimit}
              >
                <Send size={15} /> Send
              </button>
            )}
          </div>
          <div className={`composer-meta ${overLimit ? 'over' : ''}`}>
            <span>Limit: {MAX_MESSAGE_TOKENS} tokens (English ~{MAX_MESSAGE_CHARS} chars • Telugu/Indic ~500 chars)</span>
            <span>
              {estTokens}/{MAX_MESSAGE_TOKENS} tok • {input.length}/{MAX_MESSAGE_CHARS} chars
            </span>
          </div>
        </div>
      </main>
    </div>
  )
}
