// ===== 配置 =====
// 前端由 FastAPI 同源托管（端口 8080），API 使用相对路径访问
const API_BASE_URL = '';

// ===== 状态 =====
const state = {
    slices: [],
    currentIndex: 0,
    fileName: '',
    lightboxType: null  // 'original' | 'prediction' | 'overlay'
};

// ===== DOM 引用 =====
const dom = {};

function cacheDom() {
    const ids = [
        'upload-area', 'file-input', 'upload-placeholder', 'upload-info',
        'file-name', 'reset-btn', 'viewer-placeholder', 'loading',
        'viewer-content', 'img-original', 'img-prediction', 'img-overlay',
        'slice-selector', 'diagnosis-section', 'lesion-status', 'lesion-ratio',
        'lesion-details', 'diagnosis-content',
        'toast', 'lightbox', 'lightbox-main', 'lightbox-img', 'lightbox-info',
        'lightbox-thumbs'
    ];
    ids.forEach(id => {
        dom[id] = document.getElementById(id);
    });
}

// ===== 初始化 =====
function init() {
    cacheDom();

    // 上传区点击
    dom['upload-area'].addEventListener('click', onUploadAreaClick);
    dom['file-input'].addEventListener('change', onFileSelect);

    // 重置按钮
    dom['reset-btn'].addEventListener('click', (e) => {
        e.stopPropagation();
        resetPage();
    });

    // 拖拽
    const area = dom['upload-area'];
    area.addEventListener('dragover', (e) => {
        e.preventDefault();
        area.classList.add('drag-over');
    });
    area.addEventListener('dragleave', () => {
        area.classList.remove('drag-over');
    });
    area.addEventListener('drop', (e) => {
        e.preventDefault();
        area.classList.remove('drag-over');
        const file = e.dataTransfer.files[0];
        if (file) handleFile(file);
    });

    // 图片点击 -> 全屏查看
    ['original', 'prediction', 'overlay'].forEach(type => {
        dom[`img-${type}`].style.cursor = 'zoom-in';
        dom[`img-${type}`].addEventListener('click', () => openLightbox(type));
    });

    // Lightbox 关闭
    dom['lightbox-main'].addEventListener('click', () => closeLightbox());

    // 滚轮切换切片
    dom['lightbox'].addEventListener('wheel', (e) => {
        e.preventDefault();
        navigateLightbox(e.deltaY > 0 ? 1 : -1);
    }, { passive: false });

    // 键盘事件
    document.addEventListener('keydown', (e) => {
        if (!dom['lightbox'].classList.contains('showing')) return;
        if (e.key === 'Escape') closeLightbox();
    });
}

// ===== 事件处理 =====

function onUploadAreaClick() {
    if (state.fileName) return;
    dom['file-input'].click();
}

function onFileSelect(e) {
    const file = e.target.files[0];
    if (file) handleFile(file);
}

async function handleFile(file) {
    if (!file.name.endsWith('.nii.gz')) {
        showToast('请上传 .nii.gz 格式的文件', 'error');
        return;
    }

    state.fileName = file.name;
    showLoading();

    try {
        const formData = new FormData();
        formData.append('file', file);

        const resp = await fetch(`${API_BASE_URL}/api/predict`, {
            method: 'POST',
            body: formData
        });

        if (!resp.ok) {
            const err = await resp.json().catch(() => ({}));
            throw new Error(err.message || `服务器错误 (${resp.status})`);
        }

        const data = await resp.json();

        if (!data.success) {
            throw new Error(data.message || '分析失败');
        }
        if (!data.slices || data.slices.length === 0) {
            throw new Error('未获取到有效切片');
        }

        state.slices = data.slices;
        state.currentIndex = 0;
        showResults();

    } catch (err) {
        showToast(err.message || '网络错误，请检查后端服务是否启动', 'error');
        resetPage();
    }
}

// ===== 渲染 =====

function showLoading() {
    dom['viewer-placeholder'].classList.add('hidden');
    dom['viewer-content'].classList.add('hidden');
    dom['loading'].classList.remove('hidden');
    dom['diagnosis-section'].classList.add('hidden');
}

function showResults() {
    // 上传区：显示文件名
    dom['upload-placeholder'].classList.add('hidden');
    dom['upload-info'].classList.remove('hidden');
    dom['upload-info'].classList.add('flex');
    dom['file-name'].textContent = state.fileName;
    dom['upload-area'].classList.add('uploaded');

    // 图像区
    dom['loading'].classList.add('hidden');
    dom['viewer-placeholder'].classList.add('hidden');
    dom['viewer-content'].classList.remove('hidden');

    // 诊断区
    dom['diagnosis-section'].classList.remove('hidden');

    // 渲染内容
    renderSliceSelector();
    renderSlice(0);
}

function renderSliceSelector() {
    const container = dom['slice-selector'];
    container.innerHTML = '';

    state.slices.forEach((slice, i) => {
        const btn = document.createElement('button');
        btn.textContent = i + 1;
        btn.className = 'slice-btn';
        if (slice.metrics.has_lesion) btn.classList.add('has-lesion');
        if (i === state.currentIndex) btn.classList.add('active');
        btn.addEventListener('click', () => renderSlice(i));
        container.appendChild(btn);
    });
}

function renderSlice(index) {
    state.currentIndex = index;
    const slice = state.slices[index];

    // 更新图片
    dom['img-original'].src = `${API_BASE_URL}${slice.original_url}`;
    dom['img-prediction'].src = `${API_BASE_URL}${slice.prediction_url}`;
    dom['img-overlay'].src = `${API_BASE_URL}${slice.overlay_url}`;

    // 更新选择器高亮
    dom['slice-selector'].querySelectorAll('.slice-btn').forEach((btn, i) => {
        btn.classList.toggle('active', i === index);
    });

    // 更新诊断
    updateDiagnosis(slice.metrics);
}

function updateDiagnosis(metrics) {
    const hasLesion = metrics.has_lesion;
    const ratio = metrics.lesion_ratio.toFixed(2);
    const miArea = metrics.mi_area;
    const mvoArea = metrics.mvo_area;

    // 病灶状态
    dom['lesion-status'].innerHTML = hasLesion
        ? `<span class="inline-block w-3 h-3 rounded-full bg-red-500 shrink-0"></span>
           <span class="text-red-600 font-medium">检测到病变 (MI + MVO)</span>`
        : `<span class="inline-block w-3 h-3 rounded-full bg-emerald-500 shrink-0"></span>
           <span class="text-emerald-600 font-medium">未检测到病变</span>`;

    // 病灶占比（MI+MVO比例）
    dom['lesion-ratio'].innerHTML = `
        <span class="text-slate-500 shrink-0">病变占比：</span>
        <span class="font-mono text-lg w-[40px] shrink-0 text-right ${hasLesion ? 'text-red-600' : 'text-slate-600'}">${ratio}%</span>
        <div class="w-32 h-2.5 rounded-full bg-emerald-400 overflow-hidden shrink-0" style="margin-left:10px">
            <div class="h-full rounded-full bg-red-500 transition-all duration-500" style="width: ${ratio}%"></div>
        </div>
    `;

    // MI和MVO详情
    dom['lesion-details'].innerHTML = `
        <span class="text-slate-500">
            <span class="inline-block w-2.5 h-2.5 rounded-full bg-red-500 mr-1"></span>
            MI面积: <span class="font-mono text-slate-700">${miArea}</span>
        </span>
        <span class="text-slate-400">|</span>
        <span class="text-slate-500">
            <span class="inline-block w-2.5 h-2.5 rounded-full bg-yellow-400 mr-1"></span>
            MVO面积: <span class="font-mono text-slate-700">${mvoArea}</span>
        </span>
    `;
}

// ===== 全屏查看 =====

const IMAGE_LABELS = { original: '原始图像', prediction: '分割结果', overlay: '叠加效果' };

function openLightbox(type) {
    state.lightboxType = type;
    renderLightboxThumbs();
    updateLightboxImage();
    dom['lightbox'].classList.add('showing');
    dom['lightbox'].classList.remove('hidden');
    document.body.style.overflow = 'hidden';
}

function closeLightbox() {
    dom['lightbox'].classList.remove('showing');
    dom['lightbox'].classList.add('hidden');
    dom['lightbox-img'].removeAttribute('src');
    dom['lightbox-thumbs'].innerHTML = '';
    document.body.style.overflow = '';
}

function navigateLightbox(delta) {
    const newIdx = state.currentIndex + delta;
    if (newIdx < 0 || newIdx >= state.slices.length) return;
    state.currentIndex = newIdx;
    updateLightboxImage();
    highlightThumb();
    renderSliceSelector();
    renderSlice(newIdx);
}

function renderLightboxThumbs() {
    const container = dom['lightbox-thumbs'];
    container.innerHTML = '';
    state.slices.forEach((slice, i) => {
        const img = document.createElement('img');
        img.src = `${API_BASE_URL}${slice[`${state.lightboxType}_url`]}`;
        img.className = 'lb-thumb';
        if (slice.metrics.has_lesion) img.classList.add('has-lesion');
        if (i === state.currentIndex) img.classList.add('active');
        img.addEventListener('click', (e) => {
            e.stopPropagation();
            state.currentIndex = i;
            updateLightboxImage();
            highlightThumb();
            renderSliceSelector();
            renderSlice(i);
        });
        container.appendChild(img);
    });
    highlightThumb();
}

function highlightThumb() {
    const thumbs = dom['lightbox-thumbs'].querySelectorAll('.lb-thumb');
    thumbs.forEach((t, i) => t.classList.toggle('active', i === state.currentIndex));
    const active = dom['lightbox-thumbs'].querySelector('.lb-thumb.active');
    if (active) active.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
}

function updateLightboxImage() {
    const slice = state.slices[state.currentIndex];
    dom['lightbox-img'].src = `${API_BASE_URL}${slice[`${state.lightboxType}_url`]}`;
    dom['lightbox-info'].textContent =
        `${IMAGE_LABELS[state.lightboxType]}  |  切片 ${state.currentIndex + 1} / ${state.slices.length}`;
}

// ===== 重置 =====

function resetPage() {
    state.slices = [];
    state.currentIndex = 0;
    state.fileName = '';

    dom['upload-placeholder'].classList.remove('hidden');
    dom['upload-info'].classList.add('hidden');
    dom['upload-info'].classList.remove('flex');
    dom['upload-area'].classList.remove('uploaded');
    dom['file-input'].value = '';

    dom['viewer-placeholder'].classList.remove('hidden');
    dom['viewer-content'].classList.add('hidden');
    dom['loading'].classList.add('hidden');

    dom['diagnosis-section'].classList.add('hidden');

    closeLightbox();

    dom['img-original'].removeAttribute('src');
    dom['img-prediction'].removeAttribute('src');
    dom['img-overlay'].removeAttribute('src');
}

// ===== Toast =====

function showToast(message, type = 'info') {
    const toast = dom['toast'];
    toast.textContent = message;
    toast.className = `fixed bottom-6 left-1/2 -translate-x-1/2 z-[100] ${type}`;
    void toast.offsetWidth;
    toast.style.opacity = '1';

    setTimeout(() => {
        toast.style.opacity = '0';
        setTimeout(() => {
            toast.className = 'fixed bottom-6 left-1/2 -translate-x-1/2 z-[100] hidden';
            toast.style.opacity = '';
        }, 300);
    }, 3000);
}

// ===== 启动 =====
document.addEventListener('DOMContentLoaded', init);
