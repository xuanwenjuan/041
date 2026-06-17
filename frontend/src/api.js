import axios from 'axios'

const api = axios.create({
  baseURL: '/api',
  timeout: 30000,
  headers: {
    'Content-Type': 'application/json'
  }
})

export const trainingAPI = {
  start: (totalEpisodes = 1000, saveInterval = 100) =>
    api.post('/training/start', { total_episodes: totalEpisodes, save_interval: saveInterval }),
  pause: () => api.post('/training/pause'),
  resume: () => api.post('/training/resume'),
  stop: () => api.post('/training/stop'),
  status: () => api.get('/training/status'),
  simulate: (maxSteps = 24) =>
    api.post('/training/simulate', { max_steps: maxSteps }),
  history: (limit = 100) => api.get(`/training/history?limit=${limit}`)
}

export const inferenceAPI = {
  getActions: (observations, deterministic = true) =>
    api.post('/inference/actions', { observations, deterministic }),
  getPowerFlow: (step = 0) => api.get(`/inference/powerflow?step=${step}`),
  resetEnv: () => api.get('/inference/environment/reset'),
  stepEnv: (actions) => api.post('/inference/environment/step', actions)
}

export const modelAPI = {
  list: (prefix = '') => api.get(`/models?prefix=${prefix}`),
  runs: () => api.get('/models/runs'),
  load: (runId, episode) =>
    api.post('/models/load', { run_id: runId, episode }),
  delete: (objectName) => api.delete(`/models/${objectName}`)
}

export const systemAPI = {
  status: () => api.get('/system/status'),
  topology: () => api.get('/system/topology'),
  agents: () => api.get('/system/agents'),
  queryMetrics: (measurement, field, minutes = 5) =>
    api.post('/system/metrics/query', { measurement, field, minutes })
}

export const finetuneAPI = {
  scadaSummary: () => api.get('/finetune/scada/summary'),
  scadaData: (startTime = null, endTime = null, limit = 100) =>
    api.get('/finetune/scada/data', { params: { start_time: startTime, end_time: endTime, limit } }),
  execute: (params = {}) => api.post('/finetune/execute', {
    start_time: params.startTime || null,
    end_time: params.endTime || null,
    data_limit: params.dataLimit || 500,
    finetune_epochs: params.finetuneEpochs || 5,
    learning_rate: params.learningRate || 1e-5,
    clip_eps: params.clipEps || 0.1
  }),
  restore: () => api.post('/finetune/restore'),
  history: () => api.get('/finetune/history')
}

export const faultAPI = {
  inject: (lineId) => api.post('/fault/inject', { line_id: lineId }),
  restore: (lineId) => api.post('/fault/restore', { line_id: lineId }),
  status: () => api.get('/fault/status'),
  reset: () => api.post('/fault/reset'),
  simulate: (lineId, preSteps = 12, postSteps = 24) =>
    api.post(`/fault/simulate-with-fault?line_id=${lineId}&pre_fault_steps=${preSteps}&post_fault_steps=${postSteps}`),
  report: (lineId) => api.get(`/fault/report?line_id=${lineId}`, { responseType: 'blob' })
}

export const shapleyAPI = {
  compute: (nEpisodes = 3) => api.post('/shapley/compute', { n_episodes: nEpisodes }),
  stepShapley: (observations) => api.post('/shapley/step-shapley', observations)
}

export const coordinatorAPI = {
  status: () => api.get('/coordinator/status'),
  lockAgent: (agentName, manualAction = null) =>
    api.post('/coordinator/lock', { agent_name: agentName, manual_action: manualAction }),
  unlockAgent: (agentName) =>
    api.post('/coordinator/unlock', { agent_name: agentName }),
  setAction: (agentName, action) =>
    api.post('/coordinator/set-action', { agent_name: agentName, action }),
  simulate: (maxSteps = 24) =>
    api.post('/coordinator/simulate', { max_steps: maxSteps }),
  getHybridActions: (observations) =>
    api.post('/coordinator/hybrid-actions', observations),
  telemetryHistory: (limit = 100) => api.get(`/coordinator/telemetry-history?limit=${limit}`),
  setTelemetry: (telemetry) => api.post('/coordinator/telemetry', telemetry)
}

export const comparisonAPI = {
  baselines: () => api.get('/comparison/baselines'),
  run: (maxSteps = 48, baselineType = 'equal_increment', seed = 42, realtime = false) =>
    api.post('/comparison/run', { max_steps: maxSteps, baseline_type: baselineType, seed, realtime }),
  startAsync: (maxSteps = 48, baselineType = 'equal_increment', seed = 42) =>
    api.post('/comparison/start-async', { max_steps: maxSteps, baseline_type: baselineType, seed }),
  status: () => api.get('/comparison/status')
}

export const emsAPI = {
  sendTelemetry: (telemetry) => api.post('/ems/telemetry', telemetry),
  sendSetpoints: (setpoints) => api.post('/ems/setpoints', setpoints),
  status: () => api.get('/ems/status'),
  latestTelemetry: () => api.get('/ems/telemetry/latest'),
  telemetryHistory: (limit = 100) => api.get(`/ems/telemetry/history?limit=${limit}`),
  setpointsHistory: (limit = 100) => api.get(`/ems/setpoints/history?limit=${limit}`),
  observations: () => api.get('/ems/observations')
}

export function getRealtimeWebSocket() {
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
  const host = window.location.hostname
  const wsPort = 8000
  return new WebSocket(`${protocol}//${host}:${wsPort}/system/ws/realtime`)
}

export default api
