#!/usr/bin/env python3
"""
Генерація діаграм архітектури системи AI-асистента документування.

Діаграми створені відповідно до вимог ДСТУ 3008:2015 для оформлення
рисунків у дипломних роботах:
- Підпис під рисунком: "Рисунок X.X — Назва рисунку"
- Шрифт Times New Roman (або аналог)
- Чіткі, читабельні написи
- Обмежена палітра кольорів для друку

Автор: Вадим Клименко
Дипломна робота: AI-асистент ветеринарної документації
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.patheffects as path_effects
import numpy as np
from pathlib import Path

# Налаштування шрифтів для української мови
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.unicode_minus'] = False

# Кольорова палітра (професійна, придатна для друку)
COLORS = {
    'layer_data': '#E3F2FD',       # Світло-синій
    'layer_generation': '#E8F5E9',  # Світло-зелений
    'layer_evaluation': '#FFF3E0',  # Світло-помаранчевий
    'layer_integration': '#F3E5F5', # Світло-фіолетовий
    'component': '#FFFFFF',         # Білий
    'border': '#37474F',            # Темно-сірий
    'text': '#212121',              # Майже чорний
    'arrow': '#546E7A',             # Сірий
    'highlight': '#1565C0',         # Синій для акцентів
}


def create_architecture_layers_diagram(output_path: Path, figure_number: str = "3.1"):
    """
    Створює діаграму шарів архітектури системи.

    Args:
        output_path: Шлях для збереження зображення
        figure_number: Номер рисунку для підпису
    """
    fig, ax = plt.subplots(1, 1, figsize=(14, 10), dpi=150)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 10)
    ax.axis('off')

    # Параметри шарів
    layers = [
        {
            'name': 'ШАР ІНТЕГРАЦІЇ (Integration Layer)',
            'y': 8.0,
            'color': COLORS['layer_integration'],
            'components': [
                ('API для\npetsos.app', 2.5),
                ('Webhook\nHandler', 7.0),
                ('Зворотний\nзв\'язок', 11.5),
            ]
        },
        {
            'name': 'ШАР ОЦІНКИ (Evaluation Layer)',
            'y': 5.8,
            'color': COLORS['layer_evaluation'],
            'components': [
                ('ROUGE\nMetrics', 2.5),
                ('BERTScore\nEvaluator', 7.0),
                ('LLM-as-Judge\nEvaluator', 11.5),
            ]
        },
        {
            'name': 'ШАР ГЕНЕРАЦІЇ (Generation Layer)',
            'y': 3.6,
            'color': COLORS['layer_generation'],
            'components': [
                ('Fine-tuned\nModels\n(Llama/LAPA)', 2.5),
                ('RAG\nModule\n(Pinecone)', 7.0),
                ('Prompt\nEngineering', 11.5),
            ]
        },
        {
            'name': 'ШАР ДАНИХ (Data Layer)',
            'y': 1.4,
            'color': COLORS['layer_data'],
            'components': [
                ('PostgreSQL\nConnection', 2.5),
                ('Data\nProcessor', 7.0),
                ('Training\nDataset', 11.5),
            ]
        },
    ]

    # Малюємо шари
    layer_height = 1.8
    layer_width = 12.5
    layer_x = 0.75

    for layer in layers:
        # Фон шару
        layer_bg = FancyBboxPatch(
            (layer_x, layer['y']),
            layer_width, layer_height,
            boxstyle="round,pad=0.02,rounding_size=0.1",
            facecolor=layer['color'],
            edgecolor=COLORS['border'],
            linewidth=1.5
        )
        ax.add_patch(layer_bg)

        # Назва шару
        ax.text(
            7.0, layer['y'] + layer_height - 0.25,
            layer['name'],
            ha='center', va='top',
            fontsize=11, fontweight='bold',
            color=COLORS['text']
        )

        # Компоненти
        for comp_name, comp_x in layer['components']:
            comp_box = FancyBboxPatch(
                (comp_x - 1.5, layer['y'] + 0.2),
                3.0, 1.1,
                boxstyle="round,pad=0.02,rounding_size=0.05",
                facecolor=COLORS['component'],
                edgecolor=COLORS['border'],
                linewidth=1
            )
            ax.add_patch(comp_box)

            ax.text(
                comp_x, layer['y'] + 0.75,
                comp_name,
                ha='center', va='center',
                fontsize=9,
                color=COLORS['text']
            )

    # Стрілки між шарами
    arrow_style = "Simple,tail_width=0.5,head_width=4,head_length=6"
    for i in range(len(layers) - 1):
        arrow = FancyArrowPatch(
            (7.0, layers[i+1]['y'] + layer_height + 0.05),
            (7.0, layers[i]['y'] - 0.05),
            arrowstyle=arrow_style,
            color=COLORS['arrow'],
            mutation_scale=1
        )
        ax.add_patch(arrow)

    # Заголовок (не частина рисунку за ДСТУ)
    ax.text(
        7.0, 9.7,
        'ШАРИ АРХІТЕКТУРИ СИСТЕМИ',
        ha='center', va='center',
        fontsize=14, fontweight='bold',
        color=COLORS['text']
    )

    # Рамка навколо всієї діаграми
    border = FancyBboxPatch(
        (0.3, 0.8),
        13.4, 9.1,
        boxstyle="round,pad=0.02,rounding_size=0.05",
        facecolor='none',
        edgecolor=COLORS['border'],
        linewidth=2
    )
    ax.add_patch(border)

    # Підпис рисунку за ДСТУ 3008:2015
    # fig.text(
    #     0.5, 0.02,
    #     f'Рисунок {figure_number} — Шари архітектури системи AI-асистента документування',
    #     ha='center', va='bottom',
    #     fontsize=11,
    #     color=COLORS['text']
    # )

    plt.tight_layout(rect=[0, 0.05, 1, 1])
    plt.savefig(output_path, dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print(f"✓ Збережено: {output_path}")


def create_data_flow_diagram(output_path: Path, figure_number: str = "3.2"):
    """
    Створює діаграму потоку даних системи.

    Args:
        output_path: Шлях для збереження зображення
        figure_number: Номер рисунку для підпису
    """
    fig, ax = plt.subplots(1, 1, figsize=(14, 16), dpi=150)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 16)
    ax.axis('off')

    # Стилі
    box_style = "round,pad=0.02,rounding_size=0.1"
    small_box_style = "round,pad=0.02,rounding_size=0.05"

    def draw_stage(y_pos, title, components, stage_color, stage_height=1.8):
        """Малює етап pipeline."""
        # Фон етапу
        stage_bg = FancyBboxPatch(
            (1.5, y_pos),
            11, stage_height,
            boxstyle=box_style,
            facecolor=stage_color,
            edgecolor=COLORS['border'],
            linewidth=1.5
        )
        ax.add_patch(stage_bg)

        # Назва етапу
        ax.text(
            7.0, y_pos + stage_height - 0.2,
            title,
            ha='center', va='top',
            fontsize=10, fontweight='bold',
            color=COLORS['text'],
            family='monospace'
        )

        # Компоненти
        comp_width = 2.8
        total_width = len(components) * comp_width + (len(components) - 1) * 0.3
        start_x = 7.0 - total_width / 2 + comp_width / 2

        for i, comp in enumerate(components):
            comp_x = start_x + i * (comp_width + 0.3)
            comp_box = FancyBboxPatch(
                (comp_x - comp_width/2, y_pos + 0.15),
                comp_width, 1.0,
                boxstyle=small_box_style,
                facecolor=COLORS['component'],
                edgecolor=COLORS['border'],
                linewidth=1
            )
            ax.add_patch(comp_box)

            ax.text(
                comp_x, y_pos + 0.65,
                comp,
                ha='center', va='center',
                fontsize=8,
                color=COLORS['text']
            )

        # Стрілки між компонентами
        for i in range(len(components) - 1):
            arrow_x1 = start_x + i * (comp_width + 0.3) + comp_width/2 + 0.05
            arrow_x2 = start_x + (i+1) * (comp_width + 0.3) - comp_width/2 - 0.05
            ax.annotate(
                '', xy=(arrow_x2, y_pos + 0.65),
                xytext=(arrow_x1, y_pos + 0.65),
                arrowprops=dict(arrowstyle='->', color=COLORS['arrow'], lw=1.5)
            )

    def draw_arrow_down(y_from, y_to, x=7.0):
        """Малює стрілку вниз."""
        ax.annotate(
            '', xy=(x, y_to),
            xytext=(x, y_from),
            arrowprops=dict(arrowstyle='->', color=COLORS['arrow'], lw=2)
        )

    # PostgreSQL (початок)
    db_box = FancyBboxPatch(
        (5.5, 14.5), 3, 0.8,
        boxstyle="round,pad=0.02,rounding_size=0.1",
        facecolor='#ECEFF1',
        edgecolor=COLORS['border'],
        linewidth=1.5
    )
    ax.add_patch(db_box)
    ax.text(7.0, 14.9, 'PostgreSQL БД', ha='center', va='center',
            fontsize=10, fontweight='bold', color=COLORS['text'])

    draw_arrow_down(14.5, 13.3)

    # Етап 1: Генерація
    draw_stage(
        11.3,
        '01_generate_soap_notes.py',
        ['Витягування\nконсультацій', 'Генерація\nSOAP (GPT-4)', 'Збереження\nJSON/CSV'],
        COLORS['layer_data']
    )

    draw_arrow_down(11.3, 10.1)

    # Ручна валідація
    val_box = FancyBboxPatch(
        (3.5, 9.3), 7, 0.7,
        boxstyle=box_style,
        facecolor='#FFECB3',
        edgecolor=COLORS['border'],
        linewidth=1.5
    )
    ax.add_patch(val_box)
    ax.text(7.0, 9.65, 'Ручна валідація (50–100 прикладів)', ha='center', va='center',
            fontsize=9, fontweight='bold', color=COLORS['text'])
    ax.text(7.0, 9.4, 'annotation_template.json → validated_annotations.json',
            ha='center', va='center', fontsize=8, color=COLORS['text'], style='italic')

    draw_arrow_down(9.3, 8.1)

    # Етап 2: Оцінка
    draw_stage(
        6.1,
        '02_evaluate_soap_notes.py',
        ['Завантаження\nанотацій', 'Розрахунок\nметрик', 'Звіт\nрезультатів'],
        COLORS['layer_evaluation']
    )

    draw_arrow_down(6.1, 4.9)

    # Етап 3: Підготовка
    draw_stage(
        2.9,
        '03_prepare_finetuning.py',
        ['Валідовані\nдані', 'Конвертація\nу формат', 'train.jsonl\n+ val.jsonl'],
        COLORS['layer_generation']
    )

    draw_arrow_down(2.9, 1.7)

    # Етап 4: Fine-tuning (два паралельних блоки)
    # Llama
    llama_box = FancyBboxPatch(
        (1.5, 0.3), 5, 1.3,
        boxstyle=box_style,
        facecolor=COLORS['layer_integration'],
        edgecolor=COLORS['border'],
        linewidth=1.5
    )
    ax.add_patch(llama_box)
    ax.text(4.0, 1.4, 'train_llama_sft.py', ha='center', va='top',
            fontsize=9, fontweight='bold', color=COLORS['text'], family='monospace')

    llama_inner = FancyBboxPatch(
        (1.8, 0.4), 4.4, 0.7,
        boxstyle=small_box_style,
        facecolor=COLORS['component'],
        edgecolor=COLORS['border'],
        linewidth=1
    )
    ax.add_patch(llama_inner)
    ax.text(4.0, 0.75, 'QLoRA Fine-tuning\nLlama 3.1 8B', ha='center', va='center',
            fontsize=8, color=COLORS['text'])

    # LAPA
    lapa_box = FancyBboxPatch(
        (7.5, 0.3), 5, 1.3,
        boxstyle=box_style,
        facecolor=COLORS['layer_integration'],
        edgecolor=COLORS['border'],
        linewidth=1.5
    )
    ax.add_patch(lapa_box)
    ax.text(10.0, 1.4, 'train_lapa_sft.py', ha='center', va='top',
            fontsize=9, fontweight='bold', color=COLORS['text'], family='monospace')

    lapa_inner = FancyBboxPatch(
        (7.8, 0.4), 4.4, 0.7,
        boxstyle=small_box_style,
        facecolor=COLORS['component'],
        edgecolor=COLORS['border'],
        linewidth=1
    )
    ax.add_patch(lapa_inner)
    ax.text(10.0, 0.75, 'QLoRA Fine-tuning\nLAPA v0.1.2', ha='center', va='center',
            fontsize=8, color=COLORS['text'])

    # Стрілки до fine-tuning
    ax.annotate('', xy=(4.0, 1.6), xytext=(5.5, 2.9),
                arrowprops=dict(arrowstyle='->', color=COLORS['arrow'], lw=2))
    ax.annotate('', xy=(10.0, 1.6), xytext=(8.5, 2.9),
                arrowprops=dict(arrowstyle='->', color=COLORS['arrow'], lw=2))

    # Hugging Face Hub (вихід)
    hf_llama = FancyBboxPatch(
        (2.0, -0.6), 4, 0.6,
        boxstyle=small_box_style,
        facecolor='#E8EAF6',
        edgecolor=COLORS['border'],
        linewidth=1
    )
    ax.add_patch(hf_llama)
    ax.text(4.0, -0.3, 'Hugging Face Hub', ha='center', va='center',
            fontsize=8, color=COLORS['text'])

    hf_lapa = FancyBboxPatch(
        (8.0, -0.6), 4, 0.6,
        boxstyle=small_box_style,
        facecolor='#E8EAF6',
        edgecolor=COLORS['border'],
        linewidth=1
    )
    ax.add_patch(hf_lapa)
    ax.text(10.0, -0.3, 'Hugging Face Hub', ha='center', va='center',
            fontsize=8, color=COLORS['text'])

    ax.annotate('', xy=(4.0, 0.0), xytext=(4.0, 0.3),
                arrowprops=dict(arrowstyle='->', color=COLORS['arrow'], lw=1.5))
    ax.annotate('', xy=(10.0, 0.0), xytext=(10.0, 0.3),
                arrowprops=dict(arrowstyle='->', color=COLORS['arrow'], lw=1.5))

    # Заголовок
    ax.text(7.0, 15.7, 'ПОТІК ДАНИХ СИСТЕМИ', ha='center', va='center',
            fontsize=14, fontweight='bold', color=COLORS['text'])

    # Рамка
    border = FancyBboxPatch(
        (0.8, -0.9), 12.4, 16.9,
        boxstyle="round,pad=0.02,rounding_size=0.05",
        facecolor='none',
        edgecolor=COLORS['border'],
        linewidth=2
    )
    ax.add_patch(border)

    # Підпис за ДСТУ
    # fig.text(
    #     0.5, 0.01,
    #     f'Рисунок {figure_number} — Потік даних системи AI-асистента документування',
    #     ha='center', va='bottom',
    #     fontsize=11,
    #     color=COLORS['text']
    # )

    plt.tight_layout(rect=[0, 0.03, 1, 1])
    plt.savefig(output_path, dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print(f"✓ Збережено: {output_path}")


def create_module_structure_diagram(output_path: Path, figure_number: str = "3.3"):
    """
    Створює діаграму модульної структури програмного коду.

    Args:
        output_path: Шлях для збереження зображення
        figure_number: Номер рисунку для підпису
    """
    fig, ax = plt.subplots(1, 1, figsize=(14, 14), dpi=150)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 14)
    ax.axis('off')

    # Параметри
    line_height = 0.45
    x_base = 1.0

    # Кореневий каталог
    root_y = 13.0
    root_box = FancyBboxPatch(
        (x_base, root_y - 0.25), 2.5, 0.6,
        boxstyle="round,pad=0.02,rounding_size=0.05",
        facecolor='#ECEFF1',
        edgecolor=COLORS['border'],
        linewidth=1.5
    )
    ax.add_patch(root_box)
    ax.text(x_base + 1.25, root_y + 0.05, 'diploma/', ha='center', va='center',
            fontsize=11, fontweight='bold', color=COLORS['text'], family='monospace')

    # Поточна Y позиція
    y = root_y - 0.8

    # src/ folder
    src_y = y
    src_box = FancyBboxPatch(
        (x_base + 0.5, y - 0.2), 2.2, 0.5,
        boxstyle="round,pad=0.01,rounding_size=0.03",
        facecolor=COLORS['layer_generation'],
        edgecolor=COLORS['border'],
        linewidth=1
    )
    ax.add_patch(src_box)
    ax.text(x_base + 1.6, y + 0.05, 'src/', ha='center', va='center',
            fontsize=10, fontweight='bold', color=COLORS['text'], family='monospace')
    # Лінія від root
    ax.plot([x_base + 1.25, x_base + 1.25, x_base + 0.5], [root_y - 0.25, y + 0.05, y + 0.05],
            color=COLORS['arrow'], linewidth=1.5)

    y -= line_height + 0.15

    # src/config.py
    ax.text(x_base + 1.0, y, '├─ config.py', ha='left', va='center',
            fontsize=9, color=COLORS['text'], family='monospace')
    ax.text(x_base + 5.5, y, 'Централізована конфігурація', ha='left', va='center',
            fontsize=9, color='#616161', style='italic')
    y -= line_height

    # src/data/
    data_box = FancyBboxPatch(
        (x_base + 1.0, y - 0.15), 1.8, 0.4,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor='#F5F5F5',
        edgecolor=COLORS['border'],
        linewidth=0.8
    )
    ax.add_patch(data_box)
    ax.text(x_base + 1.9, y + 0.05, 'data/', ha='center', va='center',
            fontsize=9, color=COLORS['text'], family='monospace')
    y -= line_height

    # src/data/database.py
    ax.text(x_base + 1.5, y, '├─ database.py', ha='left', va='center',
            fontsize=9, color=COLORS['text'], family='monospace')
    ax.text(x_base + 5.5, y, 'Підключення до PostgreSQL', ha='left', va='center',
            fontsize=9, color='#616161', style='italic')
    y -= line_height

    # src/data/processor.py
    ax.text(x_base + 1.5, y, '└─ processor.py', ha='left', va='center',
            fontsize=9, color=COLORS['text'], family='monospace')
    ax.text(x_base + 5.5, y, 'Обробка та експорт даних', ha='left', va='center',
            fontsize=9, color='#616161', style='italic')
    y -= line_height + 0.1

    # src/models/
    models_box = FancyBboxPatch(
        (x_base + 1.0, y - 0.15), 1.8, 0.4,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor='#F5F5F5',
        edgecolor=COLORS['border'],
        linewidth=0.8
    )
    ax.add_patch(models_box)
    ax.text(x_base + 1.9, y + 0.05, 'models/', ha='center', va='center',
            fontsize=9, color=COLORS['text'], family='monospace')
    y -= line_height

    # src/models/soap_generator.py
    ax.text(x_base + 1.5, y, '└─ soap_generator.py', ha='left', va='center',
            fontsize=9, color=COLORS['text'], family='monospace')
    ax.text(x_base + 5.5, y, 'Генератор SOAP-нотаток', ha='left', va='center',
            fontsize=9, color='#616161', style='italic')
    y -= line_height + 0.1

    # src/evaluation/
    eval_box = FancyBboxPatch(
        (x_base + 1.0, y - 0.15), 2.0, 0.4,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor='#F5F5F5',
        edgecolor=COLORS['border'],
        linewidth=0.8
    )
    ax.add_patch(eval_box)
    ax.text(x_base + 2.0, y + 0.05, 'evaluation/', ha='center', va='center',
            fontsize=9, color=COLORS['text'], family='monospace')
    y -= line_height

    # src/evaluation/metrics.py
    ax.text(x_base + 1.5, y, '└─ metrics.py', ha='left', va='center',
            fontsize=9, color=COLORS['text'], family='monospace')
    ax.text(x_base + 5.5, y, 'Метрики оцінки якості', ha='left', va='center',
            fontsize=9, color='#616161', style='italic')
    y -= line_height + 0.1

    # src/utils/
    utils_box = FancyBboxPatch(
        (x_base + 1.0, y - 0.15), 1.8, 0.4,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor='#F5F5F5',
        edgecolor=COLORS['border'],
        linewidth=0.8
    )
    ax.add_patch(utils_box)
    ax.text(x_base + 1.9, y + 0.05, 'utils/', ha='center', va='center',
            fontsize=9, color=COLORS['text'], family='monospace')
    ax.text(x_base + 5.5, y + 0.05, 'Допоміжні утиліти', ha='left', va='center',
            fontsize=9, color='#616161', style='italic')
    y -= line_height + 0.4

    # scripts/ folder
    scripts_y = y
    scripts_box = FancyBboxPatch(
        (x_base + 0.5, y - 0.2), 2.2, 0.5,
        boxstyle="round,pad=0.01,rounding_size=0.03",
        facecolor=COLORS['layer_evaluation'],
        edgecolor=COLORS['border'],
        linewidth=1
    )
    ax.add_patch(scripts_box)
    ax.text(x_base + 1.6, y + 0.05, 'scripts/', ha='center', va='center',
            fontsize=10, fontweight='bold', color=COLORS['text'], family='monospace')
    # Лінія від root
    ax.plot([x_base + 1.25, x_base + 1.25, x_base + 0.5], [src_y - 0.2, y + 0.05, y + 0.05],
            color=COLORS['arrow'], linewidth=1.5)

    y -= line_height + 0.15

    scripts = [
        ('01_generate_soap_notes.py', 'Генерація SOAP-нотаток'),
        ('02_evaluate_soap_notes.py', 'Оцінка якості'),
        ('03_prepare_finetuning.py', 'Підготовка даних'),
        ('train_llama_sft.py', 'Fine-tuning Llama 3.1'),
        ('train_lapa_sft.py', 'Fine-tuning LAPA'),
    ]

    for i, (name, desc) in enumerate(scripts):
        prefix = '└─' if i == len(scripts) - 1 else '├─'
        ax.text(x_base + 1.0, y, f'{prefix} {name}', ha='left', va='center',
                fontsize=9, color=COLORS['text'], family='monospace')
        ax.text(x_base + 5.5, y, desc, ha='left', va='center',
                fontsize=9, color='#616161', style='italic')
        y -= line_height

    y -= 0.3

    # data/ folder
    data_folder_y = y
    data_folder_box = FancyBboxPatch(
        (x_base + 0.5, y - 0.2), 2.2, 0.5,
        boxstyle="round,pad=0.01,rounding_size=0.03",
        facecolor=COLORS['layer_data'],
        edgecolor=COLORS['border'],
        linewidth=1
    )
    ax.add_patch(data_folder_box)
    ax.text(x_base + 1.6, y + 0.05, 'data/', ha='center', va='center',
            fontsize=10, fontweight='bold', color=COLORS['text'], family='monospace')
    # Лінія від root
    ax.plot([x_base + 1.25, x_base + 1.25, x_base + 0.5], [scripts_y - 0.2, y + 0.05, y + 0.05],
            color=COLORS['arrow'], linewidth=1.5)

    y -= line_height + 0.15

    data_dirs = [
        ('raw/', 'Сирі дані з БД'),
        ('processed/', 'Оброблені SOAP-нотатки'),
        ('annotations/', 'Ручні анотації'),
    ]

    for i, (name, desc) in enumerate(data_dirs):
        prefix = '└─' if i == len(data_dirs) - 1 else '├─'
        ax.text(x_base + 1.0, y, f'{prefix} {name}', ha='left', va='center',
                fontsize=9, color=COLORS['text'], family='monospace')
        ax.text(x_base + 5.5, y, desc, ha='left', va='center',
                fontsize=9, color='#616161', style='italic')
        y -= line_height

    # Легенда
    legend_x = 10.5
    legend_y = 12.0

    ax.text(legend_x, legend_y + 0.5, 'Легенда:', ha='left', va='center',
            fontsize=10, fontweight='bold', color=COLORS['text'])

    legend_items = [
        (COLORS['layer_generation'], 'Основний код (src/)'),
        (COLORS['layer_evaluation'], 'Скрипти виконання'),
        (COLORS['layer_data'], 'Директорії даних'),
    ]

    for i, (color, label) in enumerate(legend_items):
        legend_box = FancyBboxPatch(
            (legend_x, legend_y - i * 0.5 - 0.1), 0.4, 0.35,
            boxstyle="round,pad=0.01,rounding_size=0.02",
            facecolor=color,
            edgecolor=COLORS['border'],
            linewidth=0.8
        )
        ax.add_patch(legend_box)
        ax.text(legend_x + 0.6, legend_y - i * 0.5 + 0.07, label,
                ha='left', va='center',
                fontsize=9, color=COLORS['text'])

    # Рамка
    border = FancyBboxPatch(
        (0.3, y - 0.3), 13.4, 13.7 - y + 0.3,
        boxstyle="round,pad=0.02,rounding_size=0.05",
        facecolor='none',
        edgecolor=COLORS['border'],
        linewidth=2
    )
    ax.add_patch(border)

    plt.tight_layout(rect=[0, 0.02, 1, 1])
    plt.savefig(output_path, dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print(f"✓ Збережено: {output_path}")


def main():
    """Генерація всіх діаграм архітектури."""
    # Директорія для збереження
    output_dir = Path(__file__).parent.parent / "images" / "architecture"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("ГЕНЕРАЦІЯ ДІАГРАМ АРХІТЕКТУРИ СИСТЕМИ")
    print("=" * 60)
    print(f"\nВихідна директорія: {output_dir}\n")

    # Генеруємо діаграми
    create_architecture_layers_diagram(
        output_dir / "fig_3_1_architecture_layers.png",
        figure_number="3.1"
    )

    create_data_flow_diagram(
        output_dir / "fig_3_2_data_flow.png",
        figure_number="3.2"
    )

    create_module_structure_diagram(
        output_dir / "fig_3_3_module_structure.png",
        figure_number="3.3"
    )

    print("\n" + "=" * 60)
    print("ГЕНЕРАЦІЯ ЗАВЕРШЕНА!")
    print("=" * 60)
    print(f"\nСтворено файли:")
    for f in sorted(output_dir.glob("*.png")):
        print(f"  • {f.name}")
    print(f"\nДля включення в диплом використовуйте формат:")
    print("  \\includegraphics[width=\\textwidth]{images/architecture/fig_3_1_...}")


if __name__ == "__main__":
    main()
