interface StreamingTextProps {
  text: string
  className?: string
}

export function StreamingText({ text, className = '' }: StreamingTextProps) {
  return (
    <span className={`streaming-text ${className}`}>
      {text}
      <span className="cursor" aria-hidden="true">▋</span>
    </span>
  )
}