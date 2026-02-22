#!/usr/bin/env python3
"""
Генерація діаграм інтеграції з платформою petsos.app.

Діаграми створені відповідно до вимог ДСТУ 3008:2015 для оформлення
рисунків у дипломних роботах.

Автор: Вадим Клименко
Дипломна робота: AI-асистент ветеринарної документації
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
from pathlib import Path

# Налаштування шрифтів для української мови
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.unicode_minus'] = False

# Кольорова палітра (професійна, придатна для друку)
COLORS = {
    'frontend': '#E3F2FD',       # Світло-синій
    'api': '#E8F5E9',            # Світло-зелений
    'inference': '#FFF3E0',      # Світло-помаранчевий
    'database': '#F3E5F5',       # Світло-фіолетовий
    'feedback': '#FFEBEE',       # Світло-червоний
    'component': '#FFFFFF',       # Білий
    'border': '#37474F',          # Темно-сірий
    'text': '#212121',            # Майже чорний
    'arrow': '#546E7A',           # Сірий
    'highlight': '#1565C0',       # Синій для акцентів
}


def create_integration_architecture_diagram(output_path: Path, figure_number: str = "3.14.1"):
    """
    Створює діаграму архітектури інтеграції з petsos.app.
    """
    fig, ax = plt.subplots(1, 1, figsize=(14, 10), dpi=150)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 10)
    ax.axis('off')

    # Заголовок
    ax.text(7.0, 9.5, 'ТЕХНОЛОГІЧНИЙ СТЕК ІНТЕГРАЦІЇ', ha='center', va='center',
            fontsize=14, fontweight='bold', color=COLORS['text'])

    # Frontend Layer
    frontend_box = FancyBboxPatch(
        (1, 7.5), 12, 1.5,
        boxstyle="round,pad=0.02,rounding_size=0.1",
        facecolor=COLORS['frontend'],
        edgecolor=COLORS['border'],
        linewidth=1.5
    )
    ax.add_patch(frontend_box)
    ax.text(7.0, 8.8, 'FRONTEND', ha='center', va='center',
            fontsize=11, fontweight='bold', color=COLORS['text'])

    # Frontend components
    frontend_components = [
        ('Next.js 14\nApp Router', 3.5),
        ('Tailwind CSS\nUI Components', 7.0),
        ('React Query\nState Management', 10.5),
    ]

    for name, x in frontend_components:
        comp_box = FancyBboxPatch(
            (x - 1.4, 7.7), 2.8, 0.9,
            boxstyle="round,pad=0.02,rounding_size=0.05",
            facecolor=COLORS['component'],
            edgecolor=COLORS['border'],
            linewidth=1
        )
        ax.add_patch(comp_box)
        ax.text(x, 8.15, name, ha='center', va='center',
                fontsize=9, color=COLORS['text'])

    # Arrow down
    ax.annotate('', xy=(7.0, 6.3), xytext=(7.0, 7.5),
                arrowprops=dict(arrowstyle='->', color=COLORS['arrow'], lw=2))

    # API Layer
    api_box = FancyBboxPatch(
        (1, 4.8), 12, 1.5,
        boxstyle="round,pad=0.02,rounding_size=0.1",
        facecolor=COLORS['api'],
        edgecolor=COLORS['border'],
        linewidth=1.5
    )
    ax.add_patch(api_box)
    ax.text(7.0, 6.1, 'API LAYER', ha='center', va='center',
            fontsize=11, fontweight='bold', color=COLORS['text'])

    # API components
    api_components = [
        ('Next.js\nAPI Routes', 3.5),
        ('Server Actions\nForm Handling', 7.0),
        ('Auth\nMiddleware', 10.5),
    ]

    for name, x in api_components:
        comp_box = FancyBboxPatch(
            (x - 1.4, 5.0), 2.8, 0.9,
            boxstyle="round,pad=0.02,rounding_size=0.05",
            facecolor=COLORS['component'],
            edgecolor=COLORS['border'],
            linewidth=1
        )
        ax.add_patch(comp_box)
        ax.text(x, 5.45, name, ha='center', va='center',
                fontsize=9, color=COLORS['text'])

    # Arrows down (split to two)
    ax.annotate('', xy=(4.5, 3.3), xytext=(5.5, 4.8),
                arrowprops=dict(arrowstyle='->', color=COLORS['arrow'], lw=2))
    ax.annotate('', xy=(9.5, 3.3), xytext=(8.5, 4.8),
                arrowprops=dict(arrowstyle='->', color=COLORS['arrow'], lw=2))

    # Hugging Face Jobs
    hf_box = FancyBboxPatch(
        (1, 1.8), 5.5, 1.5,
        boxstyle="round,pad=0.02,rounding_size=0.1",
        facecolor=COLORS['inference'],
        edgecolor=COLORS['border'],
        linewidth=1.5
    )
    ax.add_patch(hf_box)
    ax.text(3.75, 3.1, 'HUGGING FACE JOBS', ha='center', va='center',
            fontsize=11, fontweight='bold', color=COLORS['text'])

    hf_inner = FancyBboxPatch(
        (1.3, 2.0), 4.9, 0.85,
        boxstyle="round,pad=0.02,rounding_size=0.05",
        facecolor=COLORS['component'],
        edgecolor=COLORS['border'],
        linewidth=1
    )
    ax.add_patch(hf_inner)
    ax.text(3.75, 2.4, 'LAPA / Llama\nInference', ha='center', va='center',
            fontsize=9, color=COLORS['text'])

    # PostgreSQL
    db_box = FancyBboxPatch(
        (7.5, 1.8), 5.5, 1.5,
        boxstyle="round,pad=0.02,rounding_size=0.1",
        facecolor=COLORS['database'],
        edgecolor=COLORS['border'],
        linewidth=1.5
    )
    ax.add_patch(db_box)
    ax.text(10.25, 3.1, 'POSTGRESQL', ha='center', va='center',
            fontsize=11, fontweight='bold', color=COLORS['text'])

    db_components = [
        ('SOAP Notes', 8.5),
        ('Feedback', 10.5),
        ('Conversations', 12.0),
    ]

    for i, (name, x) in enumerate(db_components):
        comp_box = FancyBboxPatch(
            (x - 0.7, 2.0), 1.4, 0.85,
            boxstyle="round,pad=0.02,rounding_size=0.03",
            facecolor=COLORS['component'],
            edgecolor=COLORS['border'],
            linewidth=1
        )
        ax.add_patch(comp_box)
        ax.text(x, 2.4, name, ha='center', va='center',
                fontsize=8, color=COLORS['text'])

    # External: petsos.app
    petsos_box = FancyBboxPatch(
        (4.5, 0.3), 5, 0.9,
        boxstyle="round,pad=0.02,rounding_size=0.1",
        facecolor='#E8EAF6',
        edgecolor=COLORS['border'],
        linewidth=1.5
    )
    ax.add_patch(petsos_box)
    ax.text(7.0, 0.75, 'petsos.app (existing platform)', ha='center', va='center',
            fontsize=10, fontweight='bold', color=COLORS['text'])

    # Arrows from petsos
    ax.annotate('', xy=(7.0, 1.8), xytext=(7.0, 1.2),
                arrowprops=dict(arrowstyle='<->', color=COLORS['highlight'], lw=2))

    # Рамка
    border = FancyBboxPatch(
        (0.5, 0.1), 13, 9.6,
        boxstyle="round,pad=0.02,rounding_size=0.05",
        facecolor='none',
        edgecolor=COLORS['border'],
        linewidth=2
    )
    ax.add_patch(border)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print(f"✓ Збережено: {output_path}")


def create_workflow_diagram(output_path: Path, figure_number: str = "3.14.2"):
    """
    Створює діаграму workflow обробки консультацій.
    """
    fig, ax = plt.subplots(1, 1, figsize=(14, 16), dpi=150)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 16)
    ax.axis('off')

    # Заголовок
    ax.text(7.0, 15.5, 'WORKFLOW ОБРОБКИ КОНСУЛЬТАЦІЙ', ha='center', va='center',
            fontsize=14, fontweight='bold', color=COLORS['text'])

    def draw_stage(y_pos, title, components, stage_color, stage_height=1.6):
        """Малює етап workflow."""
        stage_bg = FancyBboxPatch(
            (1.5, y_pos), 11, stage_height,
            boxstyle="round,pad=0.02,rounding_size=0.1",
            facecolor=stage_color,
            edgecolor=COLORS['border'],
            linewidth=1.5
        )
        ax.add_patch(stage_bg)

        ax.text(7.0, y_pos + stage_height - 0.2, title,
                ha='center', va='top',
                fontsize=10, fontweight='bold',
                color=COLORS['text'])

        comp_width = 2.6
        total_width = len(components) * comp_width + (len(components) - 1) * 0.4
        start_x = 7.0 - total_width / 2 + comp_width / 2

        for i, comp in enumerate(components):
            comp_x = start_x + i * (comp_width + 0.4)
            comp_box = FancyBboxPatch(
                (comp_x - comp_width/2, y_pos + 0.15),
                comp_width, 0.95,
                boxstyle="round,pad=0.02,rounding_size=0.05",
                facecolor=COLORS['component'],
                edgecolor=COLORS['border'],
                linewidth=1
            )
            ax.add_patch(comp_box)
            ax.text(comp_x, y_pos + 0.6, comp,
                    ha='center', va='center',
                    fontsize=8, color=COLORS['text'])

            # Arrows between components
            if i < len(components) - 1:
                ax.annotate('', xy=(comp_x + comp_width/2 + 0.1, y_pos + 0.6),
                            xytext=(comp_x + comp_width/2 + 0.3, y_pos + 0.6),
                            arrowprops=dict(arrowstyle='->', color=COLORS['arrow'], lw=1.5))

    def draw_arrow_down(y_from, y_to, x=7.0):
        ax.annotate('', xy=(x, y_to), xytext=(x, y_from),
                    arrowprops=dict(arrowstyle='->', color=COLORS['arrow'], lw=2))

    # Trigger
    trigger_box = FancyBboxPatch(
        (5, 14.0), 4, 0.8,
        boxstyle="round,pad=0.02,rounding_size=0.1",
        facecolor='#ECEFF1',
        edgecolor=COLORS['border'],
        linewidth=1.5
    )
    ax.add_patch(trigger_box)
    ax.text(7.0, 14.4, 'Завершення консультації', ha='center', va='center',
            fontsize=10, fontweight='bold', color=COLORS['text'])

    draw_arrow_down(14.0, 13.0)

    # Stage 1: Trigger
    draw_stage(11.2, 'ЕТАП 1: ТРИГЕР ОБРОБКИ',
               ['Webhook\nтригер', 'Валідація\nподії', 'Черга\nобробки'],
               COLORS['frontend'])

    draw_arrow_down(11.2, 10.2)

    # Stage 2: Data preparation
    draw_stage(8.4, 'ЕТАП 2: ПІДГОТОВКА ДАНИХ',
               ['Завантаження\nповідомлень', 'Фільтрація\nта очищення', 'Форматування\nдля моделі'],
               COLORS['api'])

    draw_arrow_down(8.4, 7.4)

    # Stage 3: Generation
    draw_stage(5.6, 'ЕТАП 3: ГЕНЕРАЦІЯ SOAP',
               ['Виклик\nHF Inference', 'Парсинг\nвідповіді', 'Валідація\nструктури'],
               COLORS['inference'])

    draw_arrow_down(5.6, 4.6)

    # Stage 4: Storage
    draw_stage(2.8, 'ЕТАП 4: ЗБЕРЕЖЕННЯ',
               ['Запис\nв БД', 'Оновлення\nкешу', 'Сповіщення\nветеринару'],
               COLORS['database'])

    draw_arrow_down(2.8, 1.8)

    # Stage 5: UI
    draw_stage(0.2, 'ЕТАП 5: ВІДОБРАЖЕННЯ В UI',
               ['Dashboard\nветеринара', 'Перегляд\nнотатки', 'Редагування\nта feedback'],
               COLORS['feedback'])

    # Рамка
    border = FancyBboxPatch(
        (0.8, 0.0), 12.4, 15.7,
        boxstyle="round,pad=0.02,rounding_size=0.05",
        facecolor='none',
        edgecolor=COLORS['border'],
        linewidth=2
    )
    ax.add_patch(border)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print(f"✓ Збережено: {output_path}")


def create_feedback_loop_diagram(output_path: Path, figure_number: str = "3.14.3"):
    """
    Створює діаграму циклу зворотного зв'язку (Human-in-the-Loop).
    """
    fig, ax = plt.subplots(1, 1, figsize=(14, 12), dpi=150)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 12)
    ax.axis('off')

    # Заголовок
    ax.text(7.0, 11.5, 'ЦИКЛ ПОКРАЩЕННЯ МОДЕЛІ (HUMAN-IN-THE-LOOP)', ha='center', va='center',
            fontsize=14, fontweight='bold', color=COLORS['text'])

    # Центральний цикл
    # Model
    model_box = FancyBboxPatch(
        (1.5, 8.0), 3, 1.5,
        boxstyle="round,pad=0.02,rounding_size=0.1",
        facecolor=COLORS['inference'],
        edgecolor=COLORS['border'],
        linewidth=1.5
    )
    ax.add_patch(model_box)
    ax.text(3.0, 8.75, 'AI Модель\n(LAPA/Llama)', ha='center', va='center',
            fontsize=10, fontweight='bold', color=COLORS['text'])

    # SOAP Note
    soap_box = FancyBboxPatch(
        (5.5, 8.0), 3, 1.5,
        boxstyle="round,pad=0.02,rounding_size=0.1",
        facecolor=COLORS['api'],
        edgecolor=COLORS['border'],
        linewidth=1.5
    )
    ax.add_patch(soap_box)
    ax.text(7.0, 8.75, 'SOAP\nНотатка', ha='center', va='center',
            fontsize=10, fontweight='bold', color=COLORS['text'])

    # Expert
    expert_box = FancyBboxPatch(
        (9.5, 8.0), 3, 1.5,
        boxstyle="round,pad=0.02,rounding_size=0.1",
        facecolor=COLORS['frontend'],
        edgecolor=COLORS['border'],
        linewidth=1.5
    )
    ax.add_patch(expert_box)
    ax.text(11.0, 8.75, 'Ветеринар\n(Експерт)', ha='center', va='center',
            fontsize=10, fontweight='bold', color=COLORS['text'])

    # Arrows in cycle
    ax.annotate('', xy=(5.5, 8.75), xytext=(4.5, 8.75),
                arrowprops=dict(arrowstyle='->', color=COLORS['arrow'], lw=2))
    ax.annotate('', xy=(9.5, 8.75), xytext=(8.5, 8.75),
                arrowprops=dict(arrowstyle='->', color=COLORS['arrow'], lw=2))

    # Expert actions
    actions_box = FancyBboxPatch(
        (8.5, 5.5), 4.5, 2.0,
        boxstyle="round,pad=0.02,rounding_size=0.1",
        facecolor=COLORS['feedback'],
        edgecolor=COLORS['border'],
        linewidth=1.5
    )
    ax.add_patch(actions_box)
    ax.text(10.75, 7.2, 'Дії експерта:', ha='center', va='top',
            fontsize=10, fontweight='bold', color=COLORS['text'])

    actions = ['• Верифікація', '• Редагування', '• Відхилення', '• Оцінка якості']
    for i, action in enumerate(actions):
        ax.text(10.75, 6.7 - i * 0.35, action, ha='center', va='center',
                fontsize=9, color=COLORS['text'])

    ax.annotate('', xy=(10.75, 7.5), xytext=(10.75, 8.0),
                arrowprops=dict(arrowstyle='->', color=COLORS['arrow'], lw=2))

    # Feedback
    feedback_box = FancyBboxPatch(
        (5.5, 3.5), 3, 1.5,
        boxstyle="round,pad=0.02,rounding_size=0.1",
        facecolor=COLORS['database'],
        edgecolor=COLORS['border'],
        linewidth=1.5
    )
    ax.add_patch(feedback_box)
    ax.text(7.0, 4.25, 'Feedback\n(Зворотний\nзв\'язок)', ha='center', va='center',
            fontsize=10, fontweight='bold', color=COLORS['text'])

    ax.annotate('', xy=(7.0, 5.0), xytext=(8.5, 5.75),
                arrowprops=dict(arrowstyle='->', color=COLORS['arrow'], lw=2))

    # Training data
    training_box = FancyBboxPatch(
        (1.5, 3.5), 3, 1.5,
        boxstyle="round,pad=0.02,rounding_size=0.1",
        facecolor=COLORS['api'],
        edgecolor=COLORS['border'],
        linewidth=1.5
    )
    ax.add_patch(training_box)
    ax.text(3.0, 4.25, 'Нові\nнавчальні\nдані', ha='center', va='center',
            fontsize=10, fontweight='bold', color=COLORS['text'])

    ax.annotate('', xy=(4.5, 4.25), xytext=(5.5, 4.25),
                arrowprops=dict(arrowstyle='->', color=COLORS['arrow'], lw=2))

    # Return arrow to model
    ax.annotate('', xy=(3.0, 8.0), xytext=(3.0, 5.0),
                arrowprops=dict(arrowstyle='->', color=COLORS['highlight'], lw=2.5,
                               connectionstyle="arc3,rad=0"))

    # Feedback pipeline at bottom
    pipeline_box = FancyBboxPatch(
        (1, 0.5), 12, 2.5,
        boxstyle="round,pad=0.02,rounding_size=0.1",
        facecolor='#F5F5F5',
        edgecolor=COLORS['border'],
        linewidth=1.5
    )
    ax.add_patch(pipeline_box)
    ax.text(7.0, 2.75, 'PIPELINE АВТОМАТИЧНОГО ПОКРАЩЕННЯ', ha='center', va='center',
            fontsize=10, fontweight='bold', color=COLORS['text'])

    pipeline_steps = [
        ('Експорт\nверифікованих', 2.0),
        ('Валідація\nдатасету', 4.5),
        ('Re-training\nна HF Jobs', 7.0),
        ('Оцінка\nмоделі', 9.5),
        ('Deployment\n(якщо краща)', 12.0),
    ]

    for name, x in pipeline_steps:
        step_box = FancyBboxPatch(
            (x - 1.1, 0.7), 2.2, 1.0,
            boxstyle="round,pad=0.02,rounding_size=0.05",
            facecolor=COLORS['component'],
            edgecolor=COLORS['border'],
            linewidth=1
        )
        ax.add_patch(step_box)
        ax.text(x, 1.2, name, ha='center', va='center',
                fontsize=8, color=COLORS['text'])

    # Arrows between pipeline steps
    for i in range(len(pipeline_steps) - 1):
        x1 = pipeline_steps[i][1] + 1.2
        x2 = pipeline_steps[i + 1][1] - 1.2
        ax.annotate('', xy=(x2, 1.2), xytext=(x1, 1.2),
                    arrowprops=dict(arrowstyle='->', color=COLORS['arrow'], lw=1.5))

    # Рамка
    border = FancyBboxPatch(
        (0.5, 0.2), 13, 11.5,
        boxstyle="round,pad=0.02,rounding_size=0.05",
        facecolor='none',
        edgecolor=COLORS['border'],
        linewidth=2
    )
    ax.add_patch(border)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print(f"✓ Збережено: {output_path}")


def create_api_endpoints_diagram(output_path: Path, figure_number: str = "3.14.4"):
    """
    Створює діаграму структури API endpoints.
    """
    fig, ax = plt.subplots(1, 1, figsize=(14, 10), dpi=150)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 10)
    ax.axis('off')

    # Заголовок
    ax.text(7.0, 9.5, 'СТРУКТУРА API ENDPOINTS', ha='center', va='center',
            fontsize=14, fontweight='bold', color=COLORS['text'])

    # Main API Groups
    y_start = 8.5

    api_groups = [
        {
            'name': '/api/soap',
            'color': COLORS['api'],
            'endpoints': [
                ('POST /generate', 'Генерація нової SOAP-нотатки'),
                ('GET /[noteId]', 'Отримання нотатки за ID'),
                ('PUT /[noteId]', 'Оновлення нотатки'),
                ('GET /conversation/[id]', 'Всі нотатки консультації'),
            ]
        },
        {
            'name': '/api/feedback',
            'color': COLORS['feedback'],
            'endpoints': [
                ('POST /', 'Збереження зворотного зв\'язку'),
                ('GET /stats', 'Статистика feedback'),
            ]
        },
        {
            'name': '/api/conversations',
            'color': COLORS['frontend'],
            'endpoints': [
                ('GET /[customerId]', 'Консультації клієнта'),
                ('GET /[id]/messages', 'Повідомлення консультації'),
            ]
        },
    ]

    y = y_start
    for group in api_groups:
        # Group header
        group_box = FancyBboxPatch(
            (1, y - 0.4), 12, 0.8,
            boxstyle="round,pad=0.02,rounding_size=0.05",
            facecolor=group['color'],
            edgecolor=COLORS['border'],
            linewidth=1.5
        )
        ax.add_patch(group_box)
        ax.text(2.5, y, group['name'], ha='left', va='center',
                fontsize=11, fontweight='bold', color=COLORS['text'],
                family='monospace')

        y -= 1.0

        # Endpoints
        for endpoint, desc in group['endpoints']:
            endpoint_box = FancyBboxPatch(
                (1.5, y - 0.35), 4, 0.6,
                boxstyle="round,pad=0.02,rounding_size=0.03",
                facecolor=COLORS['component'],
                edgecolor=COLORS['border'],
                linewidth=1
            )
            ax.add_patch(endpoint_box)
            ax.text(3.5, y - 0.05, endpoint, ha='center', va='center',
                    fontsize=9, color=COLORS['text'], family='monospace')
            ax.text(6.0, y - 0.05, desc, ha='left', va='center',
                    fontsize=9, color='#616161', style='italic')
            y -= 0.7

        y -= 0.5

    # Auth info
    auth_box = FancyBboxPatch(
        (1, 0.5), 12, 1.2,
        boxstyle="round,pad=0.02,rounding_size=0.1",
        facecolor='#E8EAF6',
        edgecolor=COLORS['border'],
        linewidth=1.5
    )
    ax.add_patch(auth_box)
    ax.text(7.0, 1.4, 'Авторизація: Role-based (vet, admin)', ha='center', va='center',
            fontsize=10, fontweight='bold', color=COLORS['text'])
    ax.text(7.0, 0.9, 'Ветеринари мають доступ до всіх консультацій будь-якого клієнта',
            ha='center', va='center', fontsize=9, color='#616161', style='italic')

    # Рамка
    border = FancyBboxPatch(
        (0.5, 0.2), 13, 9.5,
        boxstyle="round,pad=0.02,rounding_size=0.05",
        facecolor='none',
        edgecolor=COLORS['border'],
        linewidth=2
    )
    ax.add_patch(border)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print(f"✓ Збережено: {output_path}")


def main():
    """Генерація всіх діаграм інтеграції."""
    output_dir = Path(__file__).parent.parent / "images" / "integration"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("ГЕНЕРАЦІЯ ДІАГРАМ ІНТЕГРАЦІЇ З PETSOS.APP")
    print("=" * 60)
    print(f"\nВихідна директорія: {output_dir}\n")

    create_integration_architecture_diagram(
        output_dir / "fig_integration_architecture.png",
        figure_number="3.14.1"
    )

    create_workflow_diagram(
        output_dir / "fig_workflow_processing.png",
        figure_number="3.14.2"
    )

    create_feedback_loop_diagram(
        output_dir / "fig_feedback_loop.png",
        figure_number="3.14.3"
    )

    create_api_endpoints_diagram(
        output_dir / "fig_api_endpoints.png",
        figure_number="3.14.4"
    )

    print("\n" + "=" * 60)
    print("ГЕНЕРАЦІЯ ЗАВЕРШЕНА!")
    print("=" * 60)
    print(f"\nСтворено файли:")
    for f in sorted(output_dir.glob("*.png")):
        print(f"  • {f.name}")


if __name__ == "__main__":
    main()
