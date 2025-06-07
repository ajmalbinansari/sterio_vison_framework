const AppState = {
    modules: [],
    pipeline: {
        stages: {
            input: null,
            stereo: null,
            detection: null,
            coordinates: null,
            output: null
        },
        status: 'idle'
    },
    selectedModuleType: null
};


const API = {
    async get(endpoint) {
        try {
            const response = await fetch(`/api${endpoint}`);
            return await response.json();
        } catch (error) {
            console.error(`API GET error for ${endpoint}:`, error);
            return null;
        }
    },

    async post(endpoint, data) {
        try {
            const response = await fetch(`/api${endpoint}`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(data)
            });
            return await response.json();
        } catch (error) {
            console.error(`API POST error for ${endpoint}:`, error);
            return null;
        }
    }
};


function navigateTo(url) {
    window.location.href = url;
}

function openApiDocs() {
    window.open('/docs', '_blank');
}

function setActiveNavLink() {
    const currentPath = window.location.pathname;
    const navLinks = document.querySelectorAll('.nav-link');
    
    navLinks.forEach(link => {
        link.classList.remove('active');
        if (link.getAttribute('href') === currentPath) {
            link.classList.add('active');
        }
    });
}


async function updateSystemStatus() {
    try {
        const health = await API.get('/health');
        const modules = await API.get('/modules');
        const pipelineStatus = await API.get('/pipeline/status');

        
        const modulesCountEl = document.getElementById('modules-count');
        if (modulesCountEl) {
            modulesCountEl.textContent = `${modules?.total || 0} Loaded`;
        }

        
        const pipelineStatusEl = document.getElementById('pipeline-status');
        if (pipelineStatusEl) {
            pipelineStatusEl.textContent = pipelineStatus?.status || 'Idle';
            pipelineStatusEl.className = `status-value ${pipelineStatus?.status || 'idle'}`;
        }

        
        updateActivityLog([
            {
                icon: 'fas fa-heartbeat',
                message: `System health: ${health?.status || 'unknown'}`,
                time: 'Just now'
            },
            {
                icon: 'fas fa-puzzle-piece',
                message: `${modules?.total || 0} modules available`,
                time: 'Just now'
            }
        ]);

    } catch (error) {
        console.error('Failed to update system status:', error);
    }
}

function updateActivityLog(activities) {
    const activityList = document.getElementById('activity-list');
    if (!activityList) return;

    activityList.innerHTML = activities.map(activity => `
        <div class="activity-item">
            <i class="${activity.icon} activity-icon"></i>
            <span>${activity.message}</span>
            <small class="activity-time">${activity.time}</small>
        </div>
    `).join('');
}


async function loadModules() {
    try {
        const response = await API.get('/modules');
        AppState.modules = response?.modules || [];
        
        updateModuleCategories();
        updateModulesList();
    } catch (error) {
        console.error('Failed to load modules:', error);
    }
}

function updateModuleCategories() {
    const categories = {
        stereo_vision: 0,
        object_detection: 0,
        coordinate_3d: 0,
        visualization: 0
    };

    AppState.modules.forEach(module => {
        if (categories.hasOwnProperty(module.type)) {
            categories[module.type]++;
        }
    });

    
    Object.keys(categories).forEach(category => {
        const countEl = document.querySelector(`[data-category="${category}"] .category-count`);
        if (countEl) {
            countEl.textContent = `${categories[category]} modules`;
        }
    });
}

function updateModulesList() {
    const modulesList = document.getElementById('modules-list');
    if (!modulesList) return;

    if (AppState.modules.length === 0) {
        modulesList.innerHTML = `
            <div class="empty-state">
                <i class="fas fa-puzzle-piece empty-icon"></i>
                <h3>No Modules Available</h3>
                <p>Start by adding modules to build your stereo vision pipeline.</p>
                <button class="btn primary" onclick="showAddModuleDialog()">
                    <i class="fas fa-plus"></i> Add Your First Module
                </button>
            </div>
        `;
    } else {
        modulesList.innerHTML = AppState.modules.map(module => `
            <div class="module-item" onclick="showModuleDetails('${module.id}')">
                <div class="module-icon">
                    <i class="fas fa-${getModuleIcon(module.type)}"></i>
                </div>
                <div class="module-info">
                    <h4>${module.name}</h4>
                    <p>${module.description}</p>
                    <span class="module-type">${module.type}</span>
                </div>
                <div class="module-status ${module.status}">
                    ${module.status}
                </div>
            </div>
        `).join('');
    }
}

function getModuleIcon(type) {
    const icons = {
        stereo_vision: 'eye',
        object_detection: 'search',
        coordinate_3d: 'cube',
        visualization: 'chart-line'
    };
    return icons[type] || 'puzzle-piece';
}

function showAddModuleDialog() {
    const modal = document.getElementById('add-module-modal');
    if (modal) {
        modal.style.display = 'flex';
    }
}

function closeAddModuleDialog() {
    const modal = document.getElementById('add-module-modal');
    if (modal) {
        modal.style.display = 'none';
    }
    
    
    const form = document.getElementById('add-module-form');
    if (form) {
        form.reset();
    }
}

function addModule() {
    const form = document.getElementById('add-module-form');
    if (!form) return;

    const formData = new FormData(form);
    const moduleData = {
        type: document.getElementById('module-type').value,
        name: document.getElementById('module-name-input').value,
        description: document.getElementById('module-description').value,
        id: `module_${Date.now()}`,
        status: 'available'
    };

    if (!moduleData.type || !moduleData.name) {
        alert('Please fill in required fields');
        return;
    }

    
    AppState.modules.push(moduleData);
    
    
    updateModuleCategories();
    updateModulesList();
    closeAddModuleDialog();

    
    showNotification('Module added successfully!', 'success');
}

function showModuleDetails(moduleId) {
    const module = AppState.modules.find(m => m.id === moduleId);
    if (!module) return;

    const panel = document.getElementById('module-details-panel');
    const nameEl = document.getElementById('module-name');
    const bodyEl = document.getElementById('module-details-body');

    if (panel && nameEl && bodyEl) {
        nameEl.textContent = module.name;
        bodyEl.innerHTML = `
            <div class="module-detail">
                <strong>Type:</strong> ${module.type}
            </div>
            <div class="module-detail">
                <strong>Status:</strong> ${module.status}
            </div>
            <div class="module-detail">
                <strong>Description:</strong> ${module.description}
            </div>
            <div class="module-actions">
                <button class="btn primary" onclick="configureModule('${module.id}')">
                    <i class="fas fa-cog"></i> Configure
                </button>
                <button class="btn secondary" onclick="testModule('${module.id}')">
                    <i class="fas fa-play"></i> Test
                </button>
            </div>
        `;
        panel.style.display = 'block';
    }
}

function closeModuleDetails() {
    const panel = document.getElementById('module-details-panel');
    if (panel) {
        panel.style.display = 'none';
    }
}


function initializePipelineBuilder() {
    
    const slots = document.querySelectorAll('.module-slot');
    slots.forEach(slot => {
        slot.addEventListener('click', () => {
            const type = slot.getAttribute('data-type');
            showModuleSelection(type);
        });
    });

    updatePipelineStatus();
}

function showModuleSelection(moduleType) {
    AppState.selectedModuleType = moduleType;
    
    const modal = document.getElementById('module-selection-modal');
    const title = document.getElementById('modal-title');
    const modulesList = document.getElementById('available-modules');

    if (!modal || !title || !modulesList) return;

    title.textContent = `Select ${getModuleTypeLabel(moduleType)} Module`;
    
    
    const availableModules = AppState.modules.filter(m => m.type === moduleType);
    
    if (availableModules.length === 0) {
        modulesList.innerHTML = `
            <div class="empty-state">
                <p>No ${getModuleTypeLabel(moduleType)} modules available</p>
                <button class="btn primary" onclick="closeModuleSelection(); showAddModuleDialog();">
                    <i class="fas fa-plus"></i> Add Module
                </button>
            </div>
        `;
    } else {
        modulesList.innerHTML = availableModules.map(module => `
            <div class="module-option" onclick="selectModule('${module.id}')">
                <div class="module-icon">
                    <i class="fas fa-${getModuleIcon(module.type)}"></i>
                </div>
                <div class="module-info">
                    <h4>${module.name}</h4>
                    <p>${module.description}</p>
                </div>
            </div>
        `).join('');
    }

    modal.style.display = 'flex';
}

function closeModuleSelection() {
    const modal = document.getElementById('module-selection-modal');
    if (modal) {
        modal.style.display = 'none';
    }
}

function selectModule(moduleId) {
    const module = AppState.modules.find(m => m.id === moduleId);
    if (!module || !AppState.selectedModuleType) return;

    
    AppState.pipeline.stages[AppState.selectedModuleType] = module;

    
    const slot = document.querySelector(`[data-type="${AppState.selectedModuleType}"] .module-slot`);
    if (slot) {
        slot.innerHTML = `
            <div class="selected-module">
                <i class="fas fa-${getModuleIcon(module.type)}"></i>
                <span>${module.name}</span>
                <button class="remove-btn" onclick="removeModuleFromPipeline('${AppState.selectedModuleType}')">
                    <i class="fas fa-times"></i>
                </button>
            </div>
        `;
    }

    closeModuleSelection();
    updatePipelineStatus();
    showNotification(`${module.name} added to pipeline`, 'success');
}

function removeModuleFromPipeline(stageType) {
    AppState.pipeline.stages[stageType] = null;
    
    const slot = document.querySelector(`[data-type="${stageType}"] .module-slot`);
    if (slot) {
        slot.innerHTML = `
            <div class="slot-placeholder">
                <i class="fas fa-plus"></i>
                <span>Add ${getModuleTypeLabel(stageType)} Module</span>
            </div>
        `;
    }
    
    updatePipelineStatus();
}

function getModuleTypeLabel(type) {
    const labels = {
        input: 'Input Source',
        stereo_vision: 'Stereo Vision',
        object_detection: 'Object Detection',
        coordinate_3d: '3D Coordinate',
        visualization: 'Visualization'
    };
    return labels[type] || type;
}

function updatePipelineStatus() {
    const configuredModules = Object.values(AppState.pipeline.stages).filter(m => m !== null).length;
    const totalStages = Object.keys(AppState.pipeline.stages).length;
    
    const stateEl = document.getElementById('pipeline-state');
    const modulesLoadedEl = document.getElementById('modules-loaded');
    const runBtn = document.getElementById('run-btn');

    if (stateEl) {
        if (configuredModules === 0) {
            stateEl.textContent = 'Not Configured';
            stateEl.className = 'status-value idle';
        } else if (configuredModules < totalStages) {
            stateEl.textContent = 'Partially Configured';
            stateEl.className = 'status-value warning';
        } else {
            stateEl.textContent = 'Ready to Run';
            stateEl.className = 'status-value online';
        }
    }

    if (modulesLoadedEl) {
        modulesLoadedEl.textContent = `${configuredModules}/${totalStages}`;
    }

    if (runBtn) {
        runBtn.disabled = configuredModules < totalStages;
    }
}

function loadTemplate(templateName) {
    
    const templates = {
        basic_stereo: {
            stereo_vision: 'SGBM Processor',
            visualization: 'OpenCV Visualizer'
        },
        object_detection: {
            object_detection: 'YOLOv8 Detector',
            visualization: 'Detection Visualizer'
        },
        full_3d: {
            stereo_vision: 'SGBM Processor',
            object_detection: 'YOLOv8 Detector',
            coordinate_3d: 'Triangulation Calculator',
            visualization: '3D Visualizer'
        }
    };

    const template = templates[templateName];
    if (template) {
        
        clearPipeline();
        
        
        showNotification(`Template "${templateName}" loaded`, 'success');
    }
}

function clearPipeline() {
    AppState.pipeline.stages = {
        input: null,
        stereo: null,
        detection: null,
        coordinates: null,
        output: null
    };

    
    const slots = document.querySelectorAll('.module-slot');
    slots.forEach(slot => {
        const type = slot.getAttribute('data-type');
        slot.innerHTML = `
            <div class="slot-placeholder">
                <i class="fas fa-plus"></i>
                <span>Add ${getModuleTypeLabel(type)} Module</span>
            </div>
        `;
    });

    updatePipelineStatus();
    showNotification('Pipeline cleared', 'info');
}

function savePipeline() {
    const configuredModules = Object.values(AppState.pipeline.stages).filter(m => m !== null);
    
    if (configuredModules.length === 0) {
        showNotification('No modules configured to save', 'warning');
        return;
    }

    
    showNotification('Pipeline configuration saved', 'success');
}

function runPipeline() {
    const configuredModules = Object.values(AppState.pipeline.stages).filter(m => m !== null).length;
    const totalStages = Object.keys(AppState.pipeline.stages).length;
    
    if (configuredModules < totalStages) {
        showNotification('Pipeline is not fully configured', 'warning');
        return;
    }

    AppState.pipeline.status = 'running';
    showNotification('Pipeline started successfully', 'success');
    
    
    const lastRunEl = document.getElementById('last-run');
    if (lastRunEl) {
        lastRunEl.textContent = new Date().toLocaleTimeString();
    }
}

function stopPipeline() {
    AppState.pipeline.status = 'idle';
    showNotification('Pipeline stopped', 'info');
}


function showNotification(message, type = 'info') {
    
    const notification = document.createElement('div');
    notification.className = `notification ${type}`;
    notification.innerHTML = `
        <i class="fas fa-${getNotificationIcon(type)}"></i>
        <span>${message}</span>
        <button onclick="this.parentElement.remove()">
            <i class="fas fa-times"></i>
        </button>
    `;

    
    document.body.appendChild(notification);

    
    setTimeout(() => {
        if (notification.parentElement) {
            notification.remove();
        }
    }, 3000);
}

function getNotificationIcon(type) {
    const icons = {
        success: 'check-circle',
        warning: 'exclamation-triangle',
        error: 'exclamation-circle',
        info: 'info-circle'
    };
    return icons[type] || 'info-circle';
}


function configureModule(moduleId) {
    showNotification(`Configuring module ${moduleId}`, 'info');
}

function testModule(moduleId) {
    showNotification(`Testing module ${moduleId}`, 'info');
}


document.addEventListener('DOMContentLoaded', function() {
    
    document.addEventListener('click', function(event) {
        if (event.target.classList.contains('modal')) {
            event.target.style.display = 'none';
        }
    });

    
    const path = window.location.pathname;
    if (path === '/') {
        updateSystemStatus();
    } else if (path === '/modules') {
        loadModules();
    } else if (path === '/pipeline') {
        initializePipelineBuilder();
    }
});