import { useEffect, useRef, useState } from 'react'
import './MobileCamera.css'

const API = `${window.location.protocol}//${window.location.hostname}:8000`

function MobileCamera() {
  const videoRef = useRef(null)
  const canvasRef = useRef(null)
  const streamRef = useRef(null)
  const intervalRef = useRef(null)
  const sendingRef = useRef(false)

  const [cameraActive, setCameraActive] = useState(false)
  const [status, setStatus] = useState('STOPPED')
  const [error, setError] = useState('')

  const stopCamera = async () => {
    clearInterval(intervalRef.current)
    intervalRef.current = null

    if (streamRef.current) {
      streamRef.current.getTracks().forEach(track => track.stop())
      streamRef.current = null
    }

    if (videoRef.current) {
      videoRef.current.srcObject = null
    }

    setCameraActive(false)
    setStatus('STOPPED')

    try {
      await fetch(`${API}/api/mobile-camera/stop`, {
        method: 'POST',
      })
    } catch {
      console.warn('Could not notify backend that camera stopped.')
    }
  }

  const sendFrame = async () => {
    if (
      !videoRef.current ||
      !canvasRef.current ||
      sendingRef.current ||
      videoRef.current.readyState < 2
    ) {
      return
    }

    sendingRef.current = true

    try {
      const video = videoRef.current
      const canvas = canvasRef.current
      const context = canvas.getContext('2d')

      // Keep the on-phone preview at full camera quality, but send a
      // bandwidth-friendly frame to the laptop AI pipeline.
      const uploadScale = Math.min(1, 640 / video.videoWidth)
      canvas.width = Math.max(1, Math.round(video.videoWidth * uploadScale))
      canvas.height = Math.max(1, Math.round(video.videoHeight * uploadScale))

      context.drawImage(video, 0, 0, canvas.width, canvas.height)

      const blob = await new Promise(resolve => {
        canvas.toBlob(resolve, 'image/jpeg', 0.68)
      })

      if (!blob) return

      const response = await fetch(`${API}/api/mobile-camera/frame`, {
        method: 'POST',
        headers: {
          'Content-Type': 'image/jpeg',
        },
        body: blob,
      })

      if (!response.ok) {
        throw new Error(`Frame upload failed: ${response.status}`)
      }

      setStatus('RUNNING')
    } catch (err) {
      console.error('Frame transmission error:', err)
      setError(err.message)
    } finally {
      sendingRef.current = false
    }
  }

  const startCamera = async () => {
    setError('')
    setStatus('STARTING')

    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error('Camera access is unavailable. Please use HTTPS.')
      }

      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: 'environment' },
          width: { ideal: 1280 },
          height: { ideal: 720 },
          aspectRatio: { ideal: 16 / 9 },
        },
        audio: false,
      })

      streamRef.current = stream
      videoRef.current.srcObject = stream

      await videoRef.current.play()

      const response = await fetch(`${API}/api/mobile-camera/start`, {
        method: 'POST',
      })

      if (!response.ok) {
        throw new Error(`Backend start failed: ${response.status}`)
      }

      setCameraActive(true)

      intervalRef.current = setInterval(sendFrame, 200)

    } catch (err) {
      console.error('Camera startup error:', err)

      setError(err.message)
      setStatus('ERROR')

      if (streamRef.current) {
        streamRef.current.getTracks().forEach(track => track.stop())
        streamRef.current = null
      }

      if (videoRef.current) {
        videoRef.current.srcObject = null
      }

      try {
        await fetch(`${API}/api/mobile-camera/stop`, {
          method: 'POST',
        })
      } catch {
        // Backend may not have started.
      }
    }
  }

  useEffect(() => {
    return () => {
      clearInterval(intervalRef.current)

      if (streamRef.current) {
        streamRef.current.getTracks().forEach(track => track.stop())
      }

      fetch(`${API}/api/mobile-camera/stop`, {
        method: 'POST',
      }).catch(() => {})
    }
  }, [])

  return (
    <main className="mobile-camera-page">
      <header className="mobile-camera-header">
        <h1>SixthSense</h1>
        <p>Mobile Camera Interface</p>
      </header>

      <section className="mobile-camera-card">
        <div className="mobile-camera-status">
          <span className={`status-indicator ${status.toLowerCase()}`} />
          Camera: {status}
        </div>

        <div className="mobile-video-container">
          <video
            ref={videoRef}
            autoPlay
            muted
            playsInline
          />

          {!cameraActive && (
            <div className="camera-placeholder">
              <p>Camera is currently stopped</p>
              <p>Start your camera to begin detection.</p>
            </div>
          )}
        </div>

        <canvas ref={canvasRef} hidden />

        {error && (
          <div className="mobile-camera-error">
            {error}
          </div>
        )}

        <div className="mobile-camera-controls">
          {!cameraActive ? (
            <button onClick={startCamera}>
              Start Camera
            </button>
          ) : (
            <button className="stop-button" onClick={stopCamera}>
              Stop Camera
            </button>
          )}
        </div>
      </section>

      <footer className="mobile-camera-footer">
        SixthSense Assistive AI
      </footer>
    </main>
  )
}

export default MobileCamera