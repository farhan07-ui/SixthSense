
import { useState, useRef, useEffect } from 'react'
import './App.css'
import MobileCamera from './MobileCamera.jsx'

const API = `${window.location.protocol}//${window.location.hostname}:8000`

const WS_PROTOCOL = window.location.protocol === 'https:' ? 'wss:' : 'ws:'

const WS = `${WS_PROTOCOL}//${window.location.hostname}:8000/ws/monitor`

const DETECTION_WS = `${WS_PROTOCOL}//${window.location.hostname}:8000/ws/detections`

function Dashboard() {
  const [data, setData] = useState({
    version: '1.0',
    timestamp: new Date().toISOString(),
    objects: [],
    movement_warning: 'WAITING FOR DETECTION'
  })

  const [backendStatus, setBackendStatus] = useState('CONNECTING')
  const [cameraStatus, setCameraStatus] = useState('STOPPED')
  const [backgroundDetection, setBackgroundDetection] = useState(false)
  const [monitorConnections, setMonitorConnections] = useState(0)
  const [detectionHistory, setDetectionHistory] = useState([])
  const [activeTab, setActiveTab] = useState('Overview')
  const [cameraError, setCameraError] = useState('')
  const [loading, setLoading] = useState(false)

  const wsRef = useRef(null)

  const cameraActive = cameraStatus === 'RUNNING' ||
    cameraStatus === 'STARTING'

  // Update camera status from backend
  const updateStatus = (result) => {
    if (result.status) {
      setCameraStatus(result.status)
    }

    if (typeof result.background_detection === 'boolean') {
      setBackgroundDetection(result.background_detection)
    }

    if (typeof result.monitor_connections === 'number') {
      setMonitorConnections(result.monitor_connections)
    }

    if (result.error) {
      setCameraError(result.error)
    } else if (result.status !== 'ERROR') {
      setCameraError('')
    }
  }

  // Connect to backend monitoring WebSocket
  useEffect(() => {
    let socket
    let reconnectTimer
    let cancelled = false

    const connect = () => {
      if (cancelled) return

      socket = new WebSocket(WS)
      wsRef.current = socket

      socket.onopen = () => {
        setBackendStatus('CONNECTED')
      }

      socket.onmessage = (event) => {
        try {
          const result = JSON.parse(event.data)

          if (result.type === 'status') {
            updateStatus(result)
            return
          }

          // Detection events are consumed from the validated /ws/detections stream.
        } catch (error) {
          console.error('Monitoring data error:', error)
        }
      }

      socket.onerror = () => {
        setBackendStatus('ERROR')
      }

      socket.onclose = () => {
        if (wsRef.current === socket) {
          wsRef.current = null
        }

        if (!cancelled) {
          setBackendStatus('DISCONNECTED')
          reconnectTimer = setTimeout(connect, 3000)
        }
      }
    }

    // Fetch initial backend status
    const fetchStatus = async () => {
      try {
        const response = await fetch(`${API}/api/detection/status`)

        if (!response.ok) {
          throw new Error('Unable to fetch backend status.')
        }

        updateStatus(await response.json())
        setBackendStatus('CONNECTED')
      } catch (error) {
        console.error(error)
        setBackendStatus('DISCONNECTED')
      }
    }

    fetchStatus()
    connect()

    return () => {
      cancelled = true
      clearTimeout(reconnectTimer)

      if (socket && (
        socket.readyState === WebSocket.OPEN ||
        socket.readyState === WebSocket.CONNECTING
      )) {
        socket.close()
      }

      wsRef.current = null
    }
  }, [])

  // Consume the versioned, schema-validated detection stream.
  useEffect(() => {
    let socket
    let reconnectTimer
    let cancelled = false

    const connect = () => {
      if (cancelled) return

      socket = new WebSocket(DETECTION_WS)

      socket.onmessage = (event) => {
        try {
          const payload = JSON.parse(event.data)
          const timestamp = new Date(payload.timestamp * 1000).toISOString()
          const objects = Array.isArray(payload.detections)
            ? payload.detections.map(item => ({
                name: item.object,
                confidence: item.confidence,
                direction: item.direction,
                relative_depth: item.relative_depth,
                distance_level: item.distance_level,
                priority_score: item.priority_score,
                priority_rank: item.priority_rank,
                priority: item.priority,
                is_primary: item.is_primary,
                bbox: item.bbox,
                alert: item.alert
              }))
            : []

          const updatedData = {
            version: payload.schema_version || '1.0',
            timestamp,
            objects,
            movement_warning: payload.movement_warning || 'NO WARNING',
            directional_summary: payload.directional_summary || {}
          }

          setData(updatedData)
          setDetectionHistory(previous => [
            {
              timestamp,
              objects,
              movement_warning: updatedData.movement_warning
            },
            ...previous
          ].slice(0, 50))
        } catch (error) {
          console.error('Validated detection data error:', error)
        }
      }

      socket.onerror = () => {
        console.error('Validated detection WebSocket error')
      }

      socket.onclose = () => {
        if (!cancelled) {
          reconnectTimer = setTimeout(connect, 3000)
        }
      }
    }

    connect()

    return () => {
      cancelled = true
      clearTimeout(reconnectTimer)
      if (socket && (
        socket.readyState === WebSocket.OPEN ||
        socket.readyState === WebSocket.CONNECTING
      )) {
        socket.close()
      }
    }
  }, [])

  // Start Python camera service
  const startDetection = async () => {
    setLoading(true)
    setCameraError('')

    try {
      const response = await fetch(`${API}/api/detection/start`, {
        method: 'POST'
      })

      const result = await response.json()

      if (!response.ok) {
        throw new Error(result.detail || 'Unable to start detection.')
      }

      updateStatus(result)
      setCameraStatus(result.status || 'STARTING')
    } catch (error) {
      console.error(error)
      setCameraError(error.message)
    } finally {
      setLoading(false)
    }
  }

  // Stop Python camera service
  const stopDetection = async () => {
    setLoading(true)
    setCameraError('')

    try {
      const response = await fetch(`${API}/api/detection/stop`, {
        method: 'POST'
      })

      const result = await response.json()

      if (!response.ok) {
        throw new Error(result.detail || 'Unable to stop detection.')
      }

      updateStatus(result)
      setCameraStatus(result.status || 'STOPPED')

      setData(previous => ({
        ...previous,
        objects: [],
        movement_warning: 'DETECTION STOPPED'
      }))
    } catch (error) {
      console.error(error)
      setCameraError(error.message)
    } finally {
      setLoading(false)
    }
  }

  // Enable or disable background detection
  const toggleBackgroundDetection = async (enabled) => {
    setLoading(true)
    setCameraError('')

    try {
      const response = await fetch(`${API}/api/detection/background`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify({ enabled })
      })

      const result = await response.json()

      if (!response.ok) {
        throw new Error(result.detail || 'Unable to update background mode.')
      }

      setBackgroundDetection(result.background_detection)

      if (result.camera) {
        updateStatus(result.camera)
      }
    } catch (error) {
      console.error(error)
      setCameraError(error.message)
    } finally {
      setLoading(false)
    }
  }

  // Clear displayed detection results
  const refreshData = () => {
    setData({
      version: '1.0',
      timestamp: new Date().toISOString(),
      objects: [],
      movement_warning: cameraActive
        ? 'WAITING FOR DETECTION'
        : 'DETECTION STOPPED'
    })
  }

  const primaryObject = data.objects.find(obj => obj.is_primary)
  const alertObject = primaryObject || data.objects[0]

  return (
    <div className="app">

      {/* SIDEBAR */}
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">S</div>
          <div>
            <h2>SixthSense</h2>
            <span>ASSISTIVE AI</span>
          </div>
        </div>

        <div className="nav-label">MAIN MENU</div>

        {['Overview', 'Detection History', 'System Status'].map(item => (
          <button
            key={item}
            className={`nav-item ${activeTab === item ? 'active' : ''}`}
            onClick={() => setActiveTab(item)}
          >
            {item === 'Overview' ? '◈' :
              item === 'Detection History' ? '◷' : '⚙'}
            <span>{item}</span>
          </button>
        ))}

        <div className="sidebar-bottom">
          <div className="connection camera-connection">
            <span className={`status-dot ${cameraActive ? 'is-online' : 'is-offline'}`}></span>
            <div>
              <strong>Camera {cameraActive ? 'Active' : 'Stopped'}</strong>
              <small>{cameraStatus}</small>
            </div>
          </div>
          <p>SixthSense v1.0.0</p>
        </div>
      </aside>

      {/* MAIN CONTENT */}
      <main className="main-content">

        <header className="topbar">
          <div>
            <p className="breadcrumb">SIXTHSENSE / DASHBOARD</p>
            <h1>{activeTab}</h1>
          </div>

          <div className="top-actions">
            <span className="live-indicator">
              <span className="status-dot"></span>
              {backendStatus}
            </span>
            <div className="avatar">SS</div>
          </div>
        </header>

        {/* OVERVIEW */}
        {activeTab === 'Overview' && (
          <>
            <section className="welcome">
              <div>
                <h2>AI Vision Monitoring</h2>
                <p>Real-time obstacle awareness and intelligent navigation assistance.</p>
              </div>
              <button className="refresh-btn" onClick={refreshData}>↻ Clear Data</button>
            </section>

            <section className="overview-layout">
              <div className="overview-main">
                <section className="panel camera-panel">
                  <div className="panel-heading">
                    <div>
                      <h3>Camera Monitoring</h3>
                      <p>Live mobile camera feed · AI obstacle analysis</p>
                    </div>
                    <span className={`demo-tag camera-state ${cameraActive ? 'active' : 'inactive'}`}>
                      <span className="state-dot" />
                      {cameraStatus}
                    </span>
                  </div>

                  <div className="camera-screen">
                    <div className="camera-overlay">
                      <span>LIVE FEED / CAM 01</span>
                      <span>{cameraActive ? '● STREAM ACTIVE' : '● STANDBY'}</span>
                    </div>
                    <div className="camera-placeholder">
                      {cameraActive ? (
                        <img
                          src={`${API}/api/camera/stream`}
                          alt="Live mobile camera preview"
                          className="live-camera-feed"
                        />
                      ) : (
                        <>
                          <div className="camera-icon">◉</div>
                          <h3>Camera Standby</h3>
                          <p>Open the mobile camera page and start the camera to begin.</p>
                        </>
                      )}
                    </div>
                    <div className="camera-footer">
                      <span>SIXTHSENSE VISION</span>
                      <span>{cameraActive ? 'RECEIVING FRAMES' : 'AWAITING CAMERA'}</span>
                    </div>
                  </div>

                  <div className="camera-toolbar">
                    <div className="camera-controls">
                      {!cameraActive ? (
                        <button className="start-camera" onClick={startDetection} disabled={loading}>
                          ▶ Start Detection
                        </button>
                      ) : (
                        <button className="stop-camera" onClick={stopDetection} disabled={loading}>
                          ■ Stop Detection
                        </button>
                      )}
                      {cameraError && <p className="camera-error">{cameraError}</p>}
                    </div>
                    <label className="background-toggle">
                      <input
                        type="checkbox"
                        checked={backgroundDetection}
                        onChange={event => toggleBackgroundDetection(event.target.checked)}
                        disabled={loading}
                      />
                      <span>Background detection</span>
                      <strong>{backgroundDetection ? 'ON' : 'OFF'}</strong>
                    </label>
                  </div>
                  <div className="camera-meta">
                    <span>ENGINE <strong>YOLO + DEPTH ANYTHING V2</strong></span>
                    <span>SERVICE <strong>{cameraStatus}</strong></span>
                  </div>
                </section>

                <section className="panel direction-panel">
                  <div className="panel-heading">
                    <div>
                      <h3>Obstacle Direction</h3>
                      <p>Spatial awareness around the camera view</p>
                    </div>
                    <span className="count-tag">LEFT · CENTRE · RIGHT</span>
                  </div>
                  <div className="direction-grid">
                    {['LEFT', 'CENTRE', 'RIGHT'].map(direction => {
                      const detected = data.objects.some(obj => obj.direction === direction)
                      return (
                        <div
                          key={direction}
                          className={`direction-box ${detected ? 'detected' : ''}`}
                        >
                          <span>
                            {direction === 'LEFT' ? '←' : direction === 'RIGHT' ? '→' : '↑'}
                          </span>
                          <small>{direction}</small>
                          <strong>{detected ? 'OBSTACLE' : 'CLEAR'}</strong>
                        </div>
                      )
                    })}
                  </div>
                </section>
              </div>

              <aside className="overview-side">
                <section className="overview-kpis">
                  <div className="stat-card">
                    <span>Total Objects</span>
                    <h2>{data.objects.length}</h2>
                    <small>Currently detected</small>
                  </div>
                  <div className="stat-card">
                    <span>Closest Object</span>
                    <h2>{primaryObject?.name || 'None'}</h2>
                    <small>{primaryObject?.distance_level || 'No distance data'}</small>
                  </div>
                </section>

                <section className="panel movement-panel">
                  <div className="panel-heading">
                    <div>
                      <h3>Movement Status</h3>
                      <p>Overall navigation warning</p>
                    </div>
                    <span className="warning-symbol">!</span>
                  </div>
                  <div className="movement-banner">
                    <span className="warning-label">CURRENT STATUS</span>
                    <strong>{data.movement_warning}</strong>
                    <small>
                      {data.objects.length > 0
                        ? 'Obstacles are being monitored in your surroundings.'
                        : cameraActive
                          ? 'Monitoring for nearby obstacles.'
                          : 'Start the camera to begin obstacle monitoring.'}
                    </small>
                  </div>
                </section>

                <section className="panel alerts-panel compact-alerts">
                  <div className="panel-heading">
                    <div>
                      <h3>Detection Alert</h3>
                      <p>Highest-priority observation</p>
                    </div>
                    <span className={`alert-status ${alertObject ? 'has-alert' : ''}`}>
                      {alertObject ? 'ACTIVE' : 'CLEAR'}
                    </span>
                  </div>
                  {alertObject ? (
                    <div className="alert-banner">
                      <span className={`alert-dot ${(alertObject.distance_level || 'unknown').toLowerCase()}`} />
                      <div>
                        <strong>{alertObject.alert || `${alertObject.name} detected`}</strong>
                        <p>{alertObject.name} · {alertObject.direction || 'Direction unknown'} · {alertObject.distance_level || 'Distance unknown'}</p>
                      </div>
                      <span className="alert-rank">#{alertObject.priority_rank ?? '—'}</span>
                    </div>
                  ) : (
                    <p className="no-alerts">No active detection alerts.</p>
                  )}
                </section>
              </aside>
            </section>

            <section className="panel objects-panel compact-objects">
              <div className="panel-heading">
                <div>
                  <h3>Detected Objects</h3>
                  <p>Essential obstacle details</p>
                </div>
                <span className="count-tag">{data.objects.length} OBJECTS</span>
              </div>
              <div className="table-wrapper">
                <table>
                  <thead>
                    <tr>
                      <th>OBJECT</th>
                      <th>DIRECTION</th>
                      <th>DISTANCE</th>
                      <th>PRIORITY</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.objects.length > 0 ? (
                      data.objects.map((obj, index) => (
                        <tr key={`${obj.name}-${index}`}>
                          <td>
                            <strong>{obj.name}</strong>
                            {obj.is_primary && <span className="primary-tag">PRIMARY</span>}
                          </td>
                          <td>{obj.direction || '—'}</td>
                          <td>
                            <span className={`distance ${(obj.distance_level || 'unknown').toLowerCase()}`}>
                              {obj.distance_level || 'UNKNOWN'}
                            </span>
                          </td>
                          <td>{obj.priority_score ?? '—'} / 3</td>
                        </tr>
                      ))
                    ) : (
                      <tr><td colSpan="4" className="empty-table">No obstacles detected yet.</td></tr>
                    )}
                  </tbody>
                </table>
              </div>
            </section>
          </>
        )}

        {/* DETECTION HISTORY */}
        {activeTab === 'Detection History' && (
          <section className="panel">
            <div className="panel-heading">
              <div>
                <h3>Detection History</h3>
                <p>Live detection records from the backend</p>
              </div>

              <span className="count-tag">
                {detectionHistory.length} RECORDS
              </span>
            </div>

            {detectionHistory.length > 0 ? (
              detectionHistory.map((record, index) => (
                <div key={`${record.timestamp}-${index}`}>
                  <div className="alert-row">
                    <span className="status-dot"></span>

                    <div>
                      <strong>{record.movement_warning}</strong>

                      <p>
                        {new Date(record.timestamp).toLocaleTimeString()}
                        {' · '}
                        {record.objects.length} objects detected
                      </p>

                      {record.objects.map((obj, objectIndex) => (
                        <p key={objectIndex}>
                          {obj.name} — {obj.distance_level} — {obj.direction}
                          {' · '}
                          Confidence: {((obj.confidence || 0) * 100).toFixed(0)}%
                        </p>
                      ))}
                    </div>
                  </div>
                </div>
              ))
            ) : (
              <p>No detection history available. Start detection to begin.</p>
            )}
          </section>
        )}

        {/* SYSTEM STATUS */}
        {activeTab === 'System Status' && (
          <section className="panel">
            <h3>System Information</h3>

            <div className="system-row">
              <span>Dashboard</span>
              <strong>Online</strong>
            </div>

            <div className="system-row">
              <span>Data Source</span>
              <strong>Live Backend WebSocket</strong>
            </div>

            <div className="system-row">
              <span>Backend API</span>
              <strong>{backendStatus}</strong>
            </div>

            <div className="system-row">
              <span>Camera</span>
              <strong>{cameraStatus}</strong>
            </div>

            <div className="system-row">
              <span>Background Detection</span>
              <strong>{backgroundDetection ? 'Enabled' : 'Disabled'}</strong>
            </div>

            <div className="system-row">
              <span>Dashboard Connections</span>
              <strong>{monitorConnections}</strong>
            </div>

            <div className="system-row">
              <span>AI Engine</span>
              <strong>YOLO + Depth Anything V2</strong>
            </div>

            <div className="system-row">
              <span>Data Version</span>
              <strong>{data.version}</strong>
            </div>

            <div className="system-row">
              <span>Detection History</span>
              <strong>{detectionHistory.length} Records</strong>
            </div>
          </section>
        )}

        <footer className="footer">
          <span>© 2026 SixthSense Assistive Technology</span>
          <span>
            Last updated: {new Date(data.timestamp).toLocaleTimeString()}
          </span>
        </footer>

      </main>
    </div>
  )
}

function App() {
  if (window.location.pathname === '/camera') {
    return <MobileCamera />
  }

  return <Dashboard />
}

export default App
