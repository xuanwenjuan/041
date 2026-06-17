<template>
  <div class="shapley-panel">
    <h4>Shapley Value 贡献分析</h4>
    <div v-if="loading" class="loading">计算中...</div>
    <div v-else-if="data" class="shapley-content">
      <div class="pie-chart">
        <svg viewBox="0 0 200 200" width="180" height="180">
          <circle
            v-for="(slice, i) in pieSlices"
            :key="i"
            cx="100" cy="100" r="80"
            fill="transparent"
            :stroke="slice.color"
            :stroke-width="40"
            :stroke-dasharray="slice.dashArray"
            :stroke-dashoffset="slice.dashOffset"
            transform="rotate(-90 100 100)"
          />
          <text x="100" y="95" text-anchor="middle" fill="#fff" font-size="12" font-weight="bold">
            {{ topAgent }}
          </text>
          <text x="100" y="112" text-anchor="middle" fill="#aaa" font-size="10">
            {{ topPct }}%
          </text>
        </svg>
      </div>
      <div class="legend-list">
        <div v-for="agent in agentList" :key="agent.name" class="legend-item">
          <span class="dot" :style="{ background: agent.color }"></span>
          <span class="name">{{ agent.label }}</span>
          <span class="pct">{{ agent.pct.toFixed(1) }}%</span>
          <div class="bar-bg">
            <div class="bar-fill" :style="{ width: agent.pct + '%', background: agent.color }"></div>
          </div>
        </div>
      </div>
      <p class="interpretation" v-if="data.interpretation">{{ data.interpretation }}</p>
    </div>
    <div v-else class="empty">
      <button class="btn" @click="compute">计算 Shapley Value</button>
    </div>
  </div>
</template>

<script setup>
import { ref, computed } from 'vue'
import { shapleyAPI } from '../api'

const data = ref(null)
const loading = ref(false)

const AGENT_COLORS = {
  pv: '#FFD700',
  bess: '#00CED1',
  diesel: '#808080',
  flex_load: '#FF6347'
}
const AGENT_LABELS = {
  pv: 'PV',
  bess: 'BESS',
  diesel: 'Diesel',
  flex_load: 'Flex Load'
}

const agentList = computed(() => {
  if (!data.value) return []
  const pcts = data.value.shapley_percentages
  return Object.keys(pcts).map(name => ({
    name,
    label: AGENT_LABELS[name] || name,
    pct: pcts[name],
    color: AGENT_COLORS[name] || '#888'
  })).sort((a, b) => b.pct - a.pct)
})

const topAgent = computed(() => {
  if (!agentList.value.length) return ''
  return agentList.value[0].label
})
const topPct = computed(() => {
  if (!agentList.value.length) return 0
  return agentList.value[0].pct.toFixed(1)
})

const pieSlices = computed(() => {
  if (!agentList.value.length) return []
  const circumference = 2 * Math.PI * 80
  let offset = 0
  return agentList.value.map(agent => {
    const length = (agent.pct / 100) * circumference
    const gap = 2
    const slice = {
      color: agent.color,
      dashArray: `${length - gap} ${circumference - length + gap}`,
      dashOffset: -offset
    }
    offset += length
    return slice
  })
})

async function compute() {
  loading.value = true
  try {
    const res = await shapleyAPI.compute(3)
    data.value = res.data
  } catch (e) {
    console.error('Shapley computation failed:', e)
  }
  loading.value = false
}

defineExpose({ compute })
</script>

<style scoped>
.shapley-panel {
  padding: 12px 16px;
  border-top: 1px solid #1e3a5f;
}
.shapley-panel h4 {
  font-size: 12px;
  color: #81d4fa;
  margin-bottom: 10px;
  text-transform: uppercase;
}
.loading {
  text-align: center;
  color: #78909c;
  padding: 20px;
  font-size: 13px;
}
.shapley-content {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 10px;
}
.pie-chart {
  margin-bottom: 4px;
}
.legend-list {
  width: 100%;
  display: flex;
  flex-direction: column;
  gap: 6px;
}
.legend-item {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 11px;
}
.dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  flex-shrink: 0;
}
.name {
  color: #b0bec5;
  width: 60px;
}
.pct {
  color: #fff;
  font-weight: bold;
  width: 40px;
  text-align: right;
  font-family: monospace;
}
.bar-bg {
  flex: 1;
  height: 6px;
  background: #1a2744;
  border-radius: 3px;
  overflow: hidden;
}
.bar-fill {
  height: 100%;
  border-radius: 3px;
  transition: width 0.5s;
}
.interpretation {
  font-size: 10px;
  color: #78909c;
  line-height: 1.4;
  text-align: justify;
  padding: 8px;
  background: #0d1b2a;
  border-radius: 4px;
  margin-top: 4px;
}
.empty {
  text-align: center;
  padding: 12px;
}
.btn {
  padding: 6px 16px;
  background: #1976d2;
  color: #fff;
  border: none;
  border-radius: 4px;
  cursor: pointer;
  font-size: 11px;
}
.btn:hover { background: #1565c0; }
</style>
