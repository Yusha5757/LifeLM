import { useState, useRef, useEffect } from 'react'

interface PromptBoxProps {
  onSubmit: (input: string) => void
  onStop: () => void
  isRunning: boolean
  disabled: boolean
  error: string | null
  value?: string
  onChange?: (value: string) => void
  placeholder?: string
}

export function PromptBox({ onSubmit, onStop, isRunning, disabled, error, value, onChange, placeholder }: PromptBoxProps) {
  const textareaRef = useRef<HTMLTextAreaElement>(null)
  const [input, setInput] = useState(value || '')

  useEffect(() => {
    textareaRef.current?.focus()
  }, [isRunning])

  useEffect(() => {
    if (value !== undefined) {
      setInput(value)
    }
  }, [value])

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && !e.nativeEvent.isComposing && !e.shiftKey && !disabled && input.trim()) {
      e.preventDefault()
      onSubmit(input)
      if (onChange === undefined) {
        setInput('')
      }
    }
  }

  const handleChange = (e: React.ChangeEvent<HTMLTextAreaElement>) => {
    const newValue = e.target.value
    setInput(newValue)
    onChange?.(newValue)
  }

  const effectivePlaceholder = placeholder || (isRunning ? 'Generating...' : 'Type your message...')

  return (
    <div className="prompt-box">
      {error && <div className="prompt-error" role="alert" id="prompt-error">{error}</div>}
      <div className="prompt-input-wrapper">
        <textarea
          ref={textareaRef}
          value={input}
          onChange={handleChange}
          onKeyDown={handleKeyDown}
          disabled={disabled}
          placeholder={effectivePlaceholder}
          rows={3}
          aria-label="Prompt input"
          aria-describedby={error ? 'prompt-error' : undefined}
        />
      </div>
      <div className="prompt-actions">
        <button
          className="btn btn-primary"
          onClick={() => onSubmit(input)}
          disabled={disabled || !input.trim()}
        >
          {isRunning ? 'Generating...' : 'Submit'}
        </button>
        {isRunning && (
          <button className="btn btn-danger" onClick={onStop}>
            Stop
          </button>
        )}
      </div>
    </div>
  )
}