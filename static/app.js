// static/app.js - Enhanced JavaScript for framework interaction

class StereoFrameworkUI {
    constructor() {
        this.baseURL = window.location.origin;
        this.activeModules = new Map();
        this.selectedModule = null;
        this.init();
    }

    init() {
        console.log('🚀 Initializing Stereo Framework UI');
        this.setupEventListeners();
        this.loadInitialData();
    }

    setupEventListeners() {
        // Navigation
        document.addEventListener('click', (e) => {
            if (e.target.matches('.nav-link')) {
                this.updateActiveNavLink(e.target);
            }
        });

        // Module category selection
        document.addEventListener('click', (e) => {
            if (e.target.closest('.category-card')) {
                this.selectModuleCategory(e.target.closest('.category-card'));
            }
        });

        // Module actions
        document.addEventListener('click', (e) => {
            if (e.target.matches('#create-demo-btn')) {
                this.createDemoStereoModule();
            }
            if (e.target.matches('.module-action-btn')) {
                this.handleModuleAction(e.target);
            }
        });

        // Pipeline slot clicks
        document.addEventListener('click', (e) => {
            if (e.target.closest('.module-slot')) {
                this.handlePipelineSlotClick(e.target.closest('.module-slot'));
            }
        });

        // Auto-refresh data every 5 seconds
        setInterval(() => {
            this.updateSystemStatus();
            this.refreshActiveModules();
        }, 5000);
    }

    async loadInitialData() {
        try {
            await this.updateSystemStatus();
            await this.loadAvailableModules();
            await this.refreshActiveModules();
        } catch (error) {
            console.error('Failed to load initial data:', error);
            this.showNotification('Failed to load framework data', 'error');
        }
    }

    async updateSystemStatus() {
        try {
            const response = await fetch(`${this.baseURL}/api/health`);
            const data = await response.json();
            
            // Update status indicators
            this.updateStatusIndicator('framework-status', 'online', 'Online');
            this.updateStatusIndicator('modules-count', '', `${data.modules_loaded || 0} Loaded`);
            
            // Update pipeline status
            const pipelineResponse = await fetch(`${this.baseURL}/api/pipeline/status`);
            const pipelineData = await pipelineResponse.json();
            this.updateStatusIndicator('pipeline-status', 
                pipelineData.configured ? 'configured' : 'idle', 
                pipelineData.status);

        } catch (error) {
            console.error('Failed to update system status:', error);
            this.updateStatusIndicator('framework-status', 'error', 'Error');
        }
    }

    updateStatusIndicator(elementId, className, text) {
        const element = document.getElementById(elementId);
        if (element) {
            element.className = `status-value ${className}`;
            element.textContent = text;
        }
    }

    async loadAvailableModules() {
        try {
            const response = await fetch(`${this.baseURL}/api/modules`);
            const data = await response.json();
            
            this.displayModules(data.modules);
            this.updateModuleCategories(data.modules);
            
        } catch (error) {
            console.error('Failed to load modules:', error);
            this.showNotification('Failed to load available modules', 'error');
        }
    }

    displayModules(modules) {
        const modulesList = document.getElementById('modules-list');
        if (!modulesList) return;

        if (modules.length === 0) {
            modulesList.innerHTML = `
                <div class="empty-state">
                    <i class="fas fa-puzzle-piece empty-icon"></i>
                    <h3>No Modules Available</h3>
                    <p>Start by adding modules to build your stereo vision pipeline.</p>
                    <button class="btn primary" onclick="stereoUI.createDemoStereoModule()">
                        <i class="fas fa-plus"></i> Create Demo Module
                    </button>
                </div>`;
            return;
        }

        const modulesHTML = modules.map(module => `
            <div class="module-card" data-module="${module.name}">
                <div class="module-header">
                    <div class="module-icon">
                        <i class="fas ${this.getModuleIcon(module.type)}"></i>
                    </div>
                    <div class="module-info">
                        <h4>${module.name}</h4>
                        <p class="module-type">${module.type.replace('_', ' ')}</p>
                        <p class="module-version">v${module.version}</p>
                    </div>
                </div>
                <div class="module-body">
                    <p class="module-description">${module.description}</p>
                    <div class="module-meta">
                        <span class="module-author">By ${module.author}</span>
                    </div>
                </div>
                <div class="module-actions">
                    <button class="btn primary module-action-btn" 
                            data-action="create" 
                            data-module="${module.name}">
                        <i class="fas fa-play"></i> Create Instance
                    </button>
                    <button class="btn secondary module-action-btn" 
                            data-action="details" 
                            data-module="${module.name}">
                        <i class="fas fa-info"></i> Details
                    </button>
                </div>
            </div>
        `).join('');

        modulesList.innerHTML = modulesHTML;
    }

    getModuleIcon(moduleType) {
        const icons = {
            'stereo_vision': 'fa-eye',
            'object_detection': 'fa-search',
            'coordinate_3d': 'fa-cube',
            'visualization': 'fa-chart-line'
        };
        return icons[moduleType] || 'fa-puzzle-piece';
    }

    updateModuleCategories(modules) {
        const categories = {};
        modules.forEach(module => {
            if (!categories[module.type]) {
                categories[module.type] = 0;
            }
            categories[module.type]++;
        });

        // Update category counts
        Object.entries(categories).forEach(([type, count]) => {
            const categoryCard = document.querySelector(`[data-category="${type}"]`);
            if (categoryCard) {
                const countElement = categoryCard.querySelector('.category-count');
                if (countElement) {
                    countElement.textContent = `${count} module${count !== 1 ? 's' : ''}`;
                }
            }
        });
    }

    async createDemoStereoModule() {
        try {
            this.showNotification('Creating demo SGBM stereo module...', 'info');
            
            const response = await fetch(`${this.baseURL}/api/dev/create-demo-stereo`, {
                method: 'POST'
            });
            
            const data = await response.json();
            
            if (data.success) {
                this.showNotification(`Demo module created: ${data.instance_id}`, 'success');
                await this.refreshActiveModules();
                
                // Switch to active modules view
                this.showActiveModulesTab();
            } else {
                throw new Error(data.message || 'Failed to create demo module');
            }
            
        } catch (error) {
            console.error('Failed to create demo module:', error);
            this.showNotification('Failed to create demo module', 'error');
        }
    }

    async handleModuleAction(button) {
        const action = button.dataset.action;
        const moduleName = button.dataset.module;
        
        try {
            switch (action) {
                case 'create':
                    await this.createModuleInstance(moduleName);
                    break;
                case 'details':
                    await this.showModuleDetails(moduleName);
                    break;
                default:
                    console.warn(`Unknown action: ${action}`);
            }
        } catch (error) {
            console.error(`Failed to handle action ${action}:`, error);
            this.showNotification(`Failed to ${action} module`, 'error');
        }
    }

    async createModuleInstance(moduleName) {
        // Show configuration dialog
        const config = await this.showModuleConfigDialog(moduleName);
        if (!config) return;

        try {
            const response = await fetch(`${this.baseURL}/api/modules/${moduleName}/create`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(config)
            });

            const data = await response.json();

            if (data.success) {
                this.showNotification(`Module instance created: ${data.instance_id}`, 'success');
                await this.refreshActiveModules();
            } else {
                throw new Error(data.message || 'Failed to create module instance');
            }

        } catch (error) {
            console.error('Failed to create module instance:', error);
            this.showNotification('Failed to create module instance', 'error');
        }
    }

    async showModuleConfigDialog(moduleName) {
        return new Promise((resolve) => {
            // Simple config for demo - in production, show proper form
            const config = {
                algorithm: moduleName.includes('SGBM') ? 'SGBM' : 'BM',
                block_size: 15,
                num_disparities: moduleName.includes('SGBM') ? 96 : 64,
                min_disparity: 0,
                uniqueness_ratio: 10
            };

            // For demo, just resolve with default config
            resolve(config);
        });
    }

    async refreshActiveModules() {
        try {
            const response = await fetch(`${this.baseURL}/api/modules/active`);
            const data = await response.json();
            
            this.activeModules.clear();
            Object.entries(data.active_modules).forEach(([id, moduleData]) => {
                this.activeModules.set(id, moduleData);
            });
            
            this.displayActiveModules();
            
        } catch (error) {
            console.error('Failed to refresh active modules:', error);
        }
    }

    displayActiveModules() {
        const activeModulesContainer = document.getElementById('active-modules-container');
        if (!activeModulesContainer) return;

        if (this.activeModules.size === 0) {
            activeModulesContainer.innerHTML = `
                <div class="empty-state">
                    <i class="fas fa-cog empty-icon"></i>
                    <h3>No Active Modules</h3>
                    <p>Create module instances to start building your pipeline.</p>
                    <button class="btn primary" id="create-demo-btn">
                        <i class="fas fa-plus"></i> Create Demo SGBM Module
                    </button>
                </div>`;
            return;
        }

        const modulesHTML = Array.from(this.activeModules.entries()).map(([id, moduleData]) => `
            <div class="active-module-card" data-instance-id="${id}">
                <div class="module-header">
                    <div class="module-icon">
                        <i class="fas ${this.getModuleIcon(this.getModuleType(moduleData.name))}"></i>
                    </div>
                    <div class="module-info">
                        <h4>${moduleData.name}</h4>
                        <p class="instance-id">Instance: ${id}</p>
                        <div class="module-status">
                            ${this.getModuleStatusHTML(moduleData.status)}
                        </div>
                    </div>
                </div>
                <div class="module-actions">
                    ${this.getModuleActionButtons(id, moduleData)}
                </div>
            </div>
        `).join('');

        activeModulesContainer.innerHTML = modulesHTML;
    }

    getModuleType(moduleName) {
        if (moduleName.includes('SGBM') || moduleName.includes('BM')) {
            return 'stereo_vision';
        }
        return 'unknown';
    }

    getModuleStatusHTML(status) {
        let statusHTML = '';
        
        if (status.calibrated !== undefined) {
            const calibratedClass = status.calibrated ? 'status-good' : 'status-warning';
            statusHTML += `<span class="status-badge ${calibratedClass}">
                ${status.calibrated ? 'Calibrated' : 'Not Calibrated'}
            </span>`;
        }
        
        if (status.baseline_distance) {
            statusHTML += `<span class="status-info">
                Baseline: ${status.baseline_distance.toFixed(1)}mm
            </span>`;
        }
        
        return statusHTML;
    }

    getModuleActionButtons(instanceId, moduleData) {
        let buttons = `
            <button class="btn secondary module-action-btn" 
                    data-action="status" 
                    data-instance="${instanceId}">
                <i class="fas fa-info"></i> Status
            </button>
            <button class="btn danger module-action-btn" 
                    data-action="delete" 
                    data-instance="${instanceId}">
                <i class="fas fa-trash"></i> Delete
            </button>`;
        
        // Add stereo-specific actions
        if (this.getModuleType(moduleData.name) === 'stereo_vision') {
            buttons = `
                <button class="btn primary module-action-btn" 
                        data-action="calibrate" 
                        data-instance="${instanceId}">
                    <i class="fas fa-calibrate"></i> Calibrate
                </button>` + buttons;
        }
        
        return buttons;
    }

    showNotification(message, type = 'info') {
        // Create notification element
        const notification = document.createElement('div');
        notification.className = `notification notification-${type}`;
        notification.innerHTML = `
            <div class="notification-content">
                <i class="fas ${this.getNotificationIcon(type)}"></i>
                <span>${message}</span>
            </div>
            <button class="notification-close" onclick="this.parentElement.remove()">
                <i class="fas fa-times"></i>
            </button>
        `;
        
        // Add to page
        let container = document.getElementById('notifications-container');
        if (!container) {
            container = document.createElement('div');
            container.id = 'notifications-container';
            container.className = 'notifications-container';
            document.body.appendChild(container);
        }
        
        container.appendChild(notification);
        
        // Auto-remove after 5 seconds
        setTimeout(() => {
            if (notification.parentElement) {
                notification.remove();
            }
        }, 5000);
    }

    getNotificationIcon(type) {
        const icons = {
            'success': 'fa-check-circle',
            'error': 'fa-exclamation-triangle',
            'warning': 'fa-exclamation-circle',
            'info': 'fa-info-circle'
        };
        return icons[type] || 'fa-info-circle';
    }

    showActiveModulesTab() {
        // Implementation depends on UI structure
        console.log('Switching to active modules view');
    }

    updateActiveNavLink(clickedLink) {
        // Remove active class from all nav links
        document.querySelectorAll('.nav-link').forEach(link => {
            link.classList.remove('active');
        });
        
        // Add active class to clicked link
        clickedLink.classList.add('active');
    }
}

// Global utility functions
function navigateTo(path) {
    window.location.href = path;
}

function openApiDocs() {
    window.open('/docs', '_blank');
}

function setActiveNavLink() {
    const currentPath = window.location.pathname;
    document.querySelectorAll('.nav-link').forEach(link => {
        link.classList.remove('active');
        if (link.getAttribute('href') === currentPath) {
            link.classList.add('active');
        }
    });
}

// Initialize global UI instance
let stereoUI;
document.addEventListener('DOMContentLoaded', function() {
    stereoUI = new StereoFrameworkUI();
    setActiveNavLink();
});

// Additional utility functions for specific pages
function showAddModuleDialog() {
    console.log('Show add module dialog');
    // Implementation for add module dialog
}

function closeAddModuleDialog() {
    console.log('Close add module dialog');
    // Implementation to close dialog
}

function addModule() {
    console.log('Add module');
    // Implementation to add module
}

function loadModules() {
    if (stereoUI) {
        stereoUI.loadAvailableModules();
    }
}

function closeModuleDetails() {
    const panel = document.getElementById('module-details-panel');
    if (panel) {
        panel.style.display = 'none';
    }
}

// Pipeline builder functions
function initializePipelineBuilder() {
    console.log('Initializing pipeline builder');
    // Implementation for pipeline builder
}

function clearPipeline() {
    console.log('Clear pipeline');
    // Implementation to clear pipeline
}

function savePipeline() {
    console.log('Save pipeline');
    // Implementation to save pipeline
}

function loadTemplate(templateName) {
    console.log(`Load template: ${templateName}`);
    // Implementation to load pipeline template
}

function runPipeline() {
    console.log('Run pipeline');
    // Implementation to run pipeline
}

function stopPipeline() {
    console.log('Stop pipeline');
    // Implementation to stop pipeline
}

function closeModuleSelection() {
    const modal = document.getElementById('module-selection-modal');
    if (modal) {
        modal.style.display = 'none';
    }
}