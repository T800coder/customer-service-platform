import { useState, useRef, useEffect } from 'react'
import './App.css'

const API_BASE = import.meta.env.VITE_API_BASE || 'http://localhost:8000'

const CATEGORY_LABELS = {
  billing: 'Billing',
  technical: 'Technical Support',
  account: 'Account',
  feature_request: 'Feature Request',
  general: 'General',
}

function CategoryBadge({ category }) {
  return (
    <span className={`badge badge-${category}`}>
      {CATEGORY_LABELS[category] || category}
    </span>
  )
}

function Message({ message }) {
  if (message.role === 'user') {
    return (
      <div className="message message-user">
        <div className="bubble bubble-user">{message.text}</div>
      </div>
    )
  }

  return (
    <div className="message message-assistant">
      <div className="bubble bubble-assistant">
        <div className="bubble-meta">
          <CategoryBadge category={message.category} />
          {message.escalation_suggested && (
            <span className="badge badge-escalate">Escalation suggested</span>
          )}
          {message.logged_as_feature_request && (
            <span className="badge badge-logged">Logged for product team</span>
          )}
          <span className="model-tag">
            {message.used_live_model ? 'Gemini (live)' : 'offline template fallback'}
          </span>
        </div>
        <div>{message.text}</div>
      </div>
    </div>
  )
}

export default function App() {
  const [messages, setMessages] = useState([
    {
      role: 'assistant',
      text: "Hi! Ask me about billing, technical issues, your account, or suggest a feature — I'll route it automatically.",
      category: 'general',
      used_live_model: false,
    },
  ])
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const scrollRef = useRef(null)

  useEffect(() => {
    scrollRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  async function sendInquiry(e) {
    e.preventDefault()
    const text = input.trim()
    if (!text || loading) return

    setMessages((prev) => [...prev, { role: 'user', text }])
    setInput('')
    setLoading(true)
    setError(null)

    try {
      const res = await fetch(`${API_BASE}/inquiry`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text }),
      })
      if (!res.ok) throw new Error(`Server responded ${res.status}`)
      const data = await res.json()

      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          text: data.response,
          category: data.category,
          used_live_model: data.used_live_model,
          escalation_suggested: data.escalation_suggested,
          logged_as_feature_request: data.logged_as_feature_request,
        },
      ])
    } catch (err) {
      setError('Could not reach the support API. Is the backend running on port 8000?')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="app">
      <header className="app-header">
        <h1>Customer Support</h1>
        <p>Gemini-powered · RAG-grounded · auto-routed</p>
      </header>

      <main className="chat-window">
        {messages.map((m, i) => (
          <Message key={i} message={m} />
        ))}
        {loading && (
          <div className="message message-assistant">
            <div className="bubble bubble-assistant bubble-loading">Thinking…</div>
          </div>
        )}
        <div ref={scrollRef} />
      </main>

      {error && <div className="error-banner">{error}</div>}

      <form className="composer" onSubmit={sendInquiry}>
        <input
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Type your question or feature request…"
          disabled={loading}
        />
        <button type="submit" disabled={loading || !input.trim()}>
          Send
        </button>
      </form>
    </div>
  )
}
