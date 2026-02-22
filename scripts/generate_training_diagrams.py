#!/usr/bin/env python3
"""
Генерація діаграм для порівняння результатів fine-tuning моделей.

Діаграми створені відповідно до вимог ДСТУ 3008:2015 для оформлення
рисунків у дипломних роботах.

Автор: Вадим Клименко
Дипломна робота: AI-асистент ветеринарної документації
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import numpy as np
from pathlib import Path

# Налаштування шрифтів для української мови
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.unicode_minus'] = False

# Кольорова палітра (професійна, придатна для друку)
COLORS = {
    'llama': '#1565C0',           # Синій для Llama
    'lapa': '#2E7D32',            # Зелений для LAPA
    'llama_light': '#E3F2FD',     # Світло-синій
    'lapa_light': '#E8F5E9',      # Світло-зелений
    'border': '#37474F',          # Темно-сірий
    'text': '#212121',            # Майже чорний
    'grid': '#E0E0E0',            # Світло-сірий для сітки
    'highlight': '#FF6F00',       # Помаранчевий для акцентів
    'background': '#FAFAFA',      # Фон
}


def create_loss_convergence_diagram(output_path: Path):
    """
    Створює діаграму збіжності Loss для обох моделей.
    """
    fig, ax = plt.subplots(1, 1, figsize=(12, 7), dpi=150)

    # Дані для Llama
    llama_steps = [0, 10, 20, 30, 40, 50, 60, 70, 80, 87]
    llama_loss = [2.10, 2.10, 1.13, 0.89, 0.79, 0.75, 0.72, 0.68, 0.66, 0.66]

    # Дані для LAPA (нормалізовані для порівняння, початковий loss 8.73 -> показуємо з 20 кроку)
    lapa_steps = [0, 10, 20, 30, 40, 50, 60, 80, 100, 120, 140, 160, 170]
    lapa_loss = [8.73, 8.73, 2.88, 1.59, 1.11, 0.86, 0.70, 0.60, 0.57, 0.65, 0.61, 0.60, 0.56]

    # Нормалізуємо LAPA кроки до відсоткового прогресу
    llama_progress = [s/87*100 for s in llama_steps]
    lapa_progress = [s/170*100 for s in lapa_steps]

    # Малюємо криві
    ax.plot(llama_progress, llama_loss, 'o-', color=COLORS['llama'],
            linewidth=2.5, markersize=8, label='Llama 3.1 8B', zorder=3)
    ax.plot(lapa_progress, lapa_loss, 's-', color=COLORS['lapa'],
            linewidth=2.5, markersize=8, label='LAPA v0.1.2', zorder=3)

    # Позначаємо фінальні значення
    ax.annotate(f'Final: {llama_loss[-1]:.2f}',
                xy=(llama_progress[-1], llama_loss[-1]),
                xytext=(llama_progress[-1]-15, llama_loss[-1]+0.3),
                fontsize=10, color=COLORS['llama'], fontweight='bold',
                arrowprops=dict(arrowstyle='->', color=COLORS['llama'], lw=1.5))

    ax.annotate(f'Final: {lapa_loss[-1]:.2f}',
                xy=(lapa_progress[-1], lapa_loss[-1]),
                xytext=(lapa_progress[-1]-15, lapa_loss[-1]-0.5),
                fontsize=10, color=COLORS['lapa'], fontweight='bold',
                arrowprops=dict(arrowstyle='->', color=COLORS['lapa'], lw=1.5))

    # Позначаємо епохи
    for epoch, pct in [(1, 33.3), (2, 66.6), (3, 100)]:
        ax.axvline(x=pct, color=COLORS['grid'], linestyle='--', alpha=0.7, zorder=1)
        ax.text(pct, 8.5, f'Епоха {epoch}', ha='center', va='bottom',
                fontsize=9, color='#757575')

    # Налаштування осей
    ax.set_xlabel('Прогрес навчання (%)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Training Loss', fontsize=12, fontweight='bold')
    ax.set_title('ДИНАМІКА ЗБІЖНОСТІ LOSS ПІД ЧАС FINE-TUNING',
                fontsize=14, fontweight='bold', pad=20)

    ax.set_xlim(-5, 105)
    ax.set_ylim(0, 9)
    ax.grid(True, alpha=0.3, zorder=0)
    ax.legend(loc='upper right', fontsize=11, framealpha=0.95)

    # Додаємо анотацію про різницю
    diff_box = FancyBboxPatch(
        (5, 6.5), 35, 2,
        boxstyle="round,pad=0.02,rounding_size=0.1",
        facecolor='#FFF8E1',
        edgecolor=COLORS['highlight'],
        linewidth=1.5
    )
    ax.add_patch(diff_box)
    ax.text(22.5, 7.5, 'LAPA досягає нижчого\nfinal loss: 0.56 vs 0.66\n(-15%)',
            ha='center', va='center', fontsize=10, fontweight='bold', color=COLORS['text'])

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✓ Збережено: {output_path}")


def create_accuracy_comparison_diagram(output_path: Path):
    """
    Створює діаграму порівняння Token Accuracy.
    """
    fig, ax = plt.subplots(1, 1, figsize=(12, 7), dpi=150)

    # Дані
    llama_steps = [10, 20, 30, 40, 50, 60, 70, 80, 87]
    llama_acc = [58.7, 76.6, 81.3, 83.3, 84.1, 85.1, 85.3, 85.7, 86.0]

    lapa_steps = [10, 20, 30, 40, 50, 100, 120, 140, 160, 170]
    lapa_acc = [50.1, 52.3, 66.4, 77.5, 81.8, 87.0, 85.4, 86.6, 86.5, 87.6]

    # Нормалізуємо до прогресу
    llama_progress = [s/87*100 for s in llama_steps]
    lapa_progress = [s/170*100 for s in lapa_steps]

    # Малюємо
    ax.plot(llama_progress, llama_acc, 'o-', color=COLORS['llama'],
            linewidth=2.5, markersize=8, label='Llama 3.1 8B', zorder=3)
    ax.plot(lapa_progress, lapa_acc, 's-', color=COLORS['lapa'],
            linewidth=2.5, markersize=8, label='LAPA v0.1.2', zorder=3)

    # Горизонтальні лінії фінальних значень
    ax.axhline(y=86.0, color=COLORS['llama'], linestyle=':', alpha=0.5, zorder=1)
    ax.axhline(y=87.6, color=COLORS['lapa'], linestyle=':', alpha=0.5, zorder=1)

    # Позначення фінальних значень
    ax.annotate(f'86.0%', xy=(100, 86.0), xytext=(103, 86.0),
                fontsize=11, color=COLORS['llama'], fontweight='bold', va='center')
    ax.annotate(f'87.6%', xy=(100, 87.6), xytext=(103, 87.6),
                fontsize=11, color=COLORS['lapa'], fontweight='bold', va='center')

    # Різниця
    ax.annotate('', xy=(108, 87.6), xytext=(108, 86.0),
                arrowprops=dict(arrowstyle='<->', color=COLORS['highlight'], lw=2))
    ax.text(111, 86.8, '+1.6%', fontsize=10, fontweight='bold',
            color=COLORS['highlight'], va='center')

    # Налаштування
    ax.set_xlabel('Прогрес навчання (%)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Token Accuracy (%)', fontsize=12, fontweight='bold')
    ax.set_title('ДИНАМІКА TOKEN ACCURACY ПІД ЧАС FINE-TUNING',
                fontsize=14, fontweight='bold', pad=20)

    ax.set_xlim(-5, 120)
    ax.set_ylim(45, 92)
    ax.grid(True, alpha=0.3, zorder=0)
    ax.legend(loc='lower right', fontsize=11, framealpha=0.95)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✓ Збережено: {output_path}")


def create_metrics_comparison_bars(output_path: Path):
    """
    Створює стовпчикову діаграму порівняння ключових метрик.
    """
    fig, axes = plt.subplots(1, 3, figsize=(14, 6), dpi=150)

    # Метрики для порівняння
    metrics = [
        ('Final Loss', [0.6634, 0.5631], 'lower'),
        ('Token Accuracy (%)', [86.0, 87.6], 'higher'),
        ('Validation Loss', [0.7508, 0.5878], 'lower'),
    ]

    bar_width = 0.35
    x = np.array([0, 0.5])

    for idx, (title, values, better) in enumerate(metrics):
        ax = axes[idx]

        bars = ax.bar(x, values, bar_width,
                     color=[COLORS['llama'], COLORS['lapa']],
                     edgecolor=COLORS['border'], linewidth=1.5)

        # Значення над стовпцями
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                   f'{val:.2f}' if 'Loss' in title else f'{val:.1f}%',
                   ha='center', va='bottom', fontsize=11, fontweight='bold')

        # Позначення кращого результату
        if better == 'lower':
            winner_idx = np.argmin(values)
        else:
            winner_idx = np.argmax(values)

        bars[winner_idx].set_edgecolor(COLORS['highlight'])
        bars[winner_idx].set_linewidth(3)

        # Різниця
        diff = values[1] - values[0]
        diff_pct = (diff / values[0]) * 100
        sign = '+' if diff > 0 else ''

        ax.text(0.25, max(values) * 1.15,
               f'{sign}{diff_pct:.1f}%',
               ha='center', va='bottom', fontsize=10,
               fontweight='bold', color=COLORS['highlight'])

        ax.set_xticks(x)
        ax.set_xticklabels(['Llama 3.1', 'LAPA'], fontsize=10)
        ax.set_title(title, fontsize=12, fontweight='bold', pad=10)
        ax.set_ylim(0, max(values) * 1.25)
        ax.grid(True, axis='y', alpha=0.3)

    fig.suptitle('ПОРІВНЯННЯ КЛЮЧОВИХ МЕТРИК FINE-TUNING',
                fontsize=14, fontweight='bold', y=1.02)

    # Легенда
    legend_elements = [
        mpatches.Patch(facecolor=COLORS['llama'], edgecolor=COLORS['border'], label='Llama 3.1 8B'),
        mpatches.Patch(facecolor=COLORS['lapa'], edgecolor=COLORS['border'], label='LAPA v0.1.2'),
    ]
    fig.legend(handles=legend_elements, loc='upper right', fontsize=10,
              bbox_to_anchor=(0.98, 0.98))

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✓ Збережено: {output_path}")


def create_efficiency_comparison(output_path: Path):
    """
    Створює діаграму порівняння ефективності навчання.
    """
    fig, ax = plt.subplots(1, 1, figsize=(12, 8), dpi=150)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 10)
    ax.axis('off')

    # Заголовок
    ax.text(6, 9.5, 'ПОРІВНЯННЯ ЕФЕКТИВНОСТІ НАВЧАННЯ',
           ha='center', va='center', fontsize=14, fontweight='bold')

    # Дані для порівняння
    comparisons = [
        ('Час навчання', '37 хв 45 с', '32 хв 21 с', '-14%', True),
        ('Throughput', '0.596 s/s', '0.695 s/s', '+17%', True),
        ('Peak VRAM', '~22 ГБ', '~20 ГБ', '-9%', True),
        ('Розмір адаптера', '101 МБ', '35 МБ', '-65%', True),
        ('Оброблено токенів', '1.38 млн', '0.69 млн', '-50%', True),
    ]

    y_start = 8.5
    row_height = 1.4

    # Заголовки колонок
    headers = ['Параметр', 'Llama 3.1', 'LAPA v0.1.2', 'Різниця']
    header_x = [1.5, 4.5, 7.5, 10.5]

    for i, (header, x) in enumerate(zip(headers, header_x)):
        ax.text(x, y_start, header, ha='center', va='center',
               fontsize=11, fontweight='bold', color=COLORS['text'])

    # Горизонтальна лінія під заголовками
    ax.axhline(y=y_start - 0.3, xmin=0.05, xmax=0.95, color=COLORS['border'], linewidth=1.5)

    # Дані
    for idx, (param, llama_val, lapa_val, diff, lapa_better) in enumerate(comparisons):
        y = y_start - (idx + 1) * row_height

        # Фон рядка (чергування)
        if idx % 2 == 0:
            rect = Rectangle((0.5, y - 0.4), 11, 0.9,
                            facecolor=COLORS['background'], edgecolor='none')
            ax.add_patch(rect)

        # Параметр
        ax.text(1.5, y, param, ha='center', va='center', fontsize=10, color=COLORS['text'])

        # Llama значення
        ax.text(4.5, y, llama_val, ha='center', va='center', fontsize=10, color=COLORS['llama'])

        # LAPA значення (виділено якщо краще)
        lapa_color = COLORS['lapa'] if lapa_better else COLORS['text']
        ax.text(7.5, y, lapa_val, ha='center', va='center', fontsize=10,
               color=lapa_color, fontweight='bold' if lapa_better else 'normal')

        # Різниця
        diff_color = COLORS['lapa'] if lapa_better else COLORS['highlight']
        ax.text(10.5, y, diff, ha='center', va='center', fontsize=10,
               fontweight='bold', color=diff_color)

    # Рамка
    border = FancyBboxPatch(
        (0.3, 0.5), 11.4, 9.2,
        boxstyle="round,pad=0.02,rounding_size=0.05",
        facecolor='none',
        edgecolor=COLORS['border'],
        linewidth=2
    )
    ax.add_patch(border)

    # Висновок
    conclusion_box = FancyBboxPatch(
        (1, 0.8), 10, 1.2,
        boxstyle="round,pad=0.02,rounding_size=0.1",
        facecolor=COLORS['lapa_light'],
        edgecolor=COLORS['lapa'],
        linewidth=1.5
    )
    ax.add_patch(conclusion_box)
    ax.text(6, 1.4, 'LAPA показує вищу ефективність за всіма параметрами',
           ha='center', va='center', fontsize=11, fontweight='bold', color=COLORS['lapa'])

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✓ Збережено: {output_path}")


def create_lora_config_comparison(output_path: Path):
    """
    Створює візуальне порівняння конфігурацій LoRA.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), dpi=150)

    # Функція для малювання конфігурації
    def draw_config(ax, title, config, color):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis('off')

        # Заголовок
        ax.text(5, 9.5, title, ha='center', va='center',
               fontsize=14, fontweight='bold', color=color)

        # Параметри
        params = list(config.items())
        y_start = 8.5

        for i, (param, value) in enumerate(params):
            y = y_start - i * 1.2

            # Рамка параметру
            box = FancyBboxPatch(
                (0.5, y - 0.4), 9, 0.9,
                boxstyle="round,pad=0.02,rounding_size=0.05",
                facecolor='white',
                edgecolor=color,
                linewidth=1
            )
            ax.add_patch(box)

            ax.text(2.5, y, param, ha='center', va='center',
                   fontsize=10, fontweight='bold', color=COLORS['text'])
            ax.text(7.5, y, str(value), ha='center', va='center',
                   fontsize=10, color=color)

        # Рамка навколо
        border = FancyBboxPatch(
            (0.2, 0.5), 9.6, 9.2,
            boxstyle="round,pad=0.02,rounding_size=0.1",
            facecolor='none',
            edgecolor=color,
            linewidth=2
        )
        ax.add_patch(border)

    # Llama конфігурація
    llama_config = {
        'LoRA Rank': 16,
        'Alpha': 32,
        'Target': 'q,k,v,o + MLP',
        'Seq Length': '1024 токенів',
        'Eff. Batch': 16,
        'Adapter Size': '84 МБ',
    }
    draw_config(axes[0], 'LLAMA 3.1 8B', llama_config, COLORS['llama'])

    # LAPA конфігурація
    lapa_config = {
        'LoRA Rank': 8,
        'Alpha': 16,
        'Target': 'q,k,v,o only',
        'Seq Length': '512 токенів',
        'Eff. Batch': 8,
        'Adapter Size': '33 МБ',
    }
    draw_config(axes[1], 'LAPA v0.1.2', lapa_config, COLORS['lapa'])

    # Загальний заголовок
    fig.suptitle('ПОРІВНЯННЯ КОНФІГУРАЦІЙ LoRA',
                fontsize=16, fontweight='bold', y=1.02)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✓ Збережено: {output_path}")


def create_training_dynamics_llama(output_path: Path):
    """
    Створює комплексну діаграму динаміки навчання Llama.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=150)

    # Дані
    steps = [10, 20, 30, 40, 50, 60, 70, 80, 87]
    loss = [2.10, 1.13, 0.89, 0.79, 0.75, 0.72, 0.68, 0.66, 0.66]
    accuracy = [58.7, 76.6, 81.3, 83.3, 84.1, 85.1, 85.3, 85.7, 86.0]
    grad_norm = [1.59, 0.44, 0.43, 0.37, 0.32, 0.34, 0.32, 0.32, 0.32]
    lr = [2.00e-4, 1.92e-4, 1.69e-4, 1.35e-4, 9.60e-5, 5.71e-5, 2.51e-5, 5.15e-6, 0]

    # Loss
    axes[0, 0].plot(steps, loss, 'o-', color=COLORS['llama'], linewidth=2, markersize=6)
    axes[0, 0].fill_between(steps, loss, alpha=0.2, color=COLORS['llama'])
    axes[0, 0].set_xlabel('Крок')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training Loss', fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].axhline(y=0.66, color='red', linestyle='--', alpha=0.5, label='Final: 0.66')
    axes[0, 0].legend(loc='upper right')

    # Accuracy
    axes[0, 1].plot(steps, accuracy, 's-', color=COLORS['llama'], linewidth=2, markersize=6)
    axes[0, 1].fill_between(steps, accuracy, alpha=0.2, color=COLORS['llama'])
    axes[0, 1].set_xlabel('Крок')
    axes[0, 1].set_ylabel('Token Accuracy (%)')
    axes[0, 1].set_title('Token Accuracy', fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].axhline(y=86.0, color='red', linestyle='--', alpha=0.5, label='Final: 86.0%')
    axes[0, 1].legend(loc='lower right')

    # Gradient Norm
    axes[1, 0].plot(steps, grad_norm, '^-', color=COLORS['llama'], linewidth=2, markersize=6)
    axes[1, 0].fill_between(steps, grad_norm, alpha=0.2, color=COLORS['llama'])
    axes[1, 0].set_xlabel('Крок')
    axes[1, 0].set_ylabel('Gradient Norm')
    axes[1, 0].set_title('Gradient Norm', fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)

    # Learning Rate
    axes[1, 1].plot(steps, [l*1e4 for l in lr], 'd-', color=COLORS['llama'], linewidth=2, markersize=6)
    axes[1, 1].fill_between(steps, [l*1e4 for l in lr], alpha=0.2, color=COLORS['llama'])
    axes[1, 1].set_xlabel('Крок')
    axes[1, 1].set_ylabel('Learning Rate (×10⁻⁴)')
    axes[1, 1].set_title('Learning Rate (Cosine Schedule)', fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)

    fig.suptitle('ДИНАМІКА НАВЧАННЯ LLAMA 3.1 8B', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✓ Збережено: {output_path}")


def create_training_dynamics_lapa(output_path: Path):
    """
    Створює комплексну діаграму динаміки навчання LAPA.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=150)

    # Дані
    steps = [10, 20, 30, 40, 50, 100, 120, 140, 160, 170]
    loss = [8.73, 2.88, 1.59, 1.11, 0.86, 0.57, 0.65, 0.61, 0.60, 0.56]
    accuracy = [50.1, 52.3, 66.4, 77.5, 81.8, 87.0, 85.4, 86.6, 86.5, 87.6]
    grad_norm = [17.25, 1.04, 0.88, 0.66, 0.59, 0.34, 0.46, 0.50, 0.48, 0.42]
    entropy = [0.25, 0.40, 0.60, 0.75, 0.81, 0.66, 0.62, 0.58, 0.56, 0.55]

    # Loss
    axes[0, 0].plot(steps, loss, 'o-', color=COLORS['lapa'], linewidth=2, markersize=6)
    axes[0, 0].fill_between(steps, loss, alpha=0.2, color=COLORS['lapa'])
    axes[0, 0].set_xlabel('Крок')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training Loss', fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].axhline(y=0.56, color='red', linestyle='--', alpha=0.5, label='Final: 0.56')
    axes[0, 0].legend(loc='upper right')

    # Accuracy
    axes[0, 1].plot(steps, accuracy, 's-', color=COLORS['lapa'], linewidth=2, markersize=6)
    axes[0, 1].fill_between(steps, accuracy, alpha=0.2, color=COLORS['lapa'])
    axes[0, 1].set_xlabel('Крок')
    axes[0, 1].set_ylabel('Token Accuracy (%)')
    axes[0, 1].set_title('Token Accuracy', fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].axhline(y=87.6, color='red', linestyle='--', alpha=0.5, label='Final: 87.6%')
    axes[0, 1].legend(loc='lower right')

    # Gradient Norm
    axes[1, 0].plot(steps, grad_norm, '^-', color=COLORS['lapa'], linewidth=2, markersize=6)
    axes[1, 0].fill_between(steps, grad_norm, alpha=0.2, color=COLORS['lapa'])
    axes[1, 0].set_xlabel('Крок')
    axes[1, 0].set_ylabel('Gradient Norm')
    axes[1, 0].set_title('Gradient Norm', fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)

    # Entropy
    axes[1, 1].plot(steps, entropy, 'd-', color=COLORS['lapa'], linewidth=2, markersize=6)
    axes[1, 1].fill_between(steps, entropy, alpha=0.2, color=COLORS['lapa'])
    axes[1, 1].set_xlabel('Крок')
    axes[1, 1].set_ylabel('Entropy')
    axes[1, 1].set_title('Model Entropy', fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)
    # Анотація про зростання/зниження
    axes[1, 1].annotate('Зростання\n(адаптація)', xy=(50, 0.81), xytext=(70, 0.85),
                       fontsize=9, ha='center',
                       arrowprops=dict(arrowstyle='->', color='gray'))
    axes[1, 1].annotate('Стабілізація', xy=(170, 0.55), xytext=(140, 0.45),
                       fontsize=9, ha='center',
                       arrowprops=dict(arrowstyle='->', color='gray'))

    fig.suptitle('ДИНАМІКА НАВЧАННЯ LAPA v0.1.2', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✓ Збережено: {output_path}")


def create_recommendation_diagram(output_path: Path):
    """
    Створює діаграму рекомендацій щодо вибору моделі.
    """
    fig, ax = plt.subplots(1, 1, figsize=(14, 10), dpi=150)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 10)
    ax.axis('off')

    # Заголовок
    ax.text(7, 9.5, 'РЕКОМЕНДАЦІЇ ЩОДО ВИБОРУ МОДЕЛІ',
           ha='center', va='center', fontsize=16, fontweight='bold')

    # Llama блок
    llama_box = FancyBboxPatch(
        (0.5, 5.5), 6, 3.5,
        boxstyle="round,pad=0.02,rounding_size=0.15",
        facecolor=COLORS['llama_light'],
        edgecolor=COLORS['llama'],
        linewidth=2
    )
    ax.add_patch(llama_box)

    ax.text(3.5, 8.7, 'LLAMA 3.1 8B', ha='center', va='center',
           fontsize=13, fontweight='bold', color=COLORS['llama'])
    ax.text(3.5, 8.3, 'Коли обирати:', ha='center', va='center',
           fontsize=10, fontweight='bold', color=COLORS['text'])

    llama_cases = [
        '• Довгі діалоги (>500 токенів)',
        '• Мультимовна підтримка',
        '• Складний reasoning',
        '• Інтеграція з Llama-екосистемою',
    ]
    for i, case in enumerate(llama_cases):
        ax.text(1.0, 7.8 - i * 0.5, case, ha='left', va='center',
               fontsize=9, color=COLORS['text'])

    # LAPA блок
    lapa_box = FancyBboxPatch(
        (7.5, 5.5), 6, 3.5,
        boxstyle="round,pad=0.02,rounding_size=0.15",
        facecolor=COLORS['lapa_light'],
        edgecolor=COLORS['lapa'],
        linewidth=2
    )
    ax.add_patch(lapa_box)

    ax.text(10.5, 8.7, 'LAPA v0.1.2', ha='center', va='center',
           fontsize=13, fontweight='bold', color=COLORS['lapa'])
    ax.text(10.5, 8.3, 'Коли обирати:', ha='center', va='center',
           fontsize=10, fontweight='bold', color=COLORS['text'])

    lapa_cases = [
        '• Українська мова',
        '• Обмежені ресурси',
        '• Компактний deployment',
        '• Максимальна точність',
    ]
    for i, case in enumerate(lapa_cases):
        ax.text(8.0, 7.8 - i * 0.5, case, ha='left', va='center',
               fontsize=9, color=COLORS['text'])

    # Рекомендація для VetSOAP-UA
    rec_box = FancyBboxPatch(
        (2, 1), 10, 3.8,
        boxstyle="round,pad=0.02,rounding_size=0.15",
        facecolor='#FFF8E1',
        edgecolor=COLORS['highlight'],
        linewidth=3
    )
    ax.add_patch(rec_box)

    ax.text(7, 4.5, 'РЕКОМЕНДАЦІЯ ДЛЯ VetSOAP-UA', ha='center', va='center',
           fontsize=12, fontweight='bold', color=COLORS['highlight'])

    ax.text(7, 3.8, 'LAPA v0.1.2', ha='center', va='center',
           fontsize=16, fontweight='bold', color=COLORS['lapa'])

    reasons = [
        '✓ Вся документація українською',
        '✓ Типові діалоги <512 токенів',
        '✓ Вища точність: 87.6% vs 86.0%',
        '✓ Нижчий loss: 0.56 vs 0.66',
        '✓ Компактний адаптер: 35 МБ',
    ]
    for i, reason in enumerate(reasons):
        ax.text(4.5 + (i % 2) * 5, 3.0 - (i // 2) * 0.5, reason,
               ha='left', va='center', fontsize=10, color=COLORS['text'])

    # Стрілка до рекомендації
    ax.annotate('', xy=(7, 5.3), xytext=(7, 5.5),
               arrowprops=dict(arrowstyle='->', color=COLORS['highlight'], lw=3))

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✓ Збережено: {output_path}")


def main():
    """Генерація всіх діаграм для порівняння fine-tuning."""
    output_dir = Path(__file__).parent.parent / "images" / "training"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("ГЕНЕРАЦІЯ ДІАГРАМ FINE-TUNING")
    print("=" * 60)
    print(f"\nВихідна директорія: {output_dir}\n")

    # Генеруємо всі діаграми
    create_loss_convergence_diagram(output_dir / "fig_loss_convergence.png")
    create_accuracy_comparison_diagram(output_dir / "fig_accuracy_comparison.png")
    create_metrics_comparison_bars(output_dir / "fig_metrics_bars.png")
    create_efficiency_comparison(output_dir / "fig_efficiency_comparison.png")
    create_lora_config_comparison(output_dir / "fig_lora_config.png")
    create_training_dynamics_llama(output_dir / "fig_llama_dynamics.png")
    create_training_dynamics_lapa(output_dir / "fig_lapa_dynamics.png")
    create_recommendation_diagram(output_dir / "fig_recommendation.png")

    print("\n" + "=" * 60)
    print("ГЕНЕРАЦІЯ ЗАВЕРШЕНА!")
    print("=" * 60)
    print(f"\nСтворено файли:")
    for f in sorted(output_dir.glob("*.png")):
        print(f"  • {f.name}")


if __name__ == "__main__":
    main()
