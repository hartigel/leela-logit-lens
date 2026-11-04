import chess
import iceberg as ice
from dataclasses import field

from leela_interp.tools import figure_helpers as fh
from leela_interp.tools.figure_helpers import HatchedRectangle

def alpha_hex(color: str, alpha_float: float) -> str:
    """
    Convert a hex color like '#FF0000' into '#FF0000AA' for alpha transparency.
    alpha_float should be in [0,1].
    """
    color = color.strip()
    if len(color) == 9:  # e.g. '#FF000080'
        color = color[:7]

    alpha_int = max(0, min(255, int(round(alpha_float * 255))))
    alpha_hex_str = hex(alpha_int)[2:].rjust(2, '0').upper()  # e.g. '7F'
    return color + alpha_hex_str


def get_top_k_moves(policy_as_dict, k=5):
    """Return the top k (move_uci, probability) pairs sorted by descending probability."""
    sorted_pairs = sorted(policy_as_dict.items(), key=lambda x: x[1], reverse=True)
    return sorted_pairs[:k]


def make_translucent_arrows(policy_as_dict, k=5, colors=[ice.Color.from_hex('#c0392b')]):
    """
    Build a dict of {move_uci: color_with_alpha} for top-k moves, so you can
    pass `arrows=...` to board.plot().
    """
    top_moves = get_top_k_moves(policy_as_dict, k=k)
    arrows = {}
    if not top_moves:
        return arrows

    top_moves.sort(key=lambda x: x[1], reverse=True)
    max_prob = top_moves[0][1]
    min_prob = top_moves[-1][1] if len(top_moves) > 1 else max_prob

    for i, (move_uci, prob) in enumerate(top_moves):
        if max_prob > min_prob:
            frac = (prob - min_prob) / (max_prob - min_prob)
        else:
            frac = 1.0
        alpha = 0.4 + 0.6 * frac
        base_color = colors[i % len(colors)]  # Cycle through colors
        color_with_alpha = alpha_hex(base_color.to_hex(), alpha)
        arrows[move_uci] = color_with_alpha

    return arrows

class PolicyBarWithColors(ice.DrawableWithChild):
    numbers: list[float]
    bar_labels: list[str]
    numbers_changed: list[float] = None
    bar_width: float = 30
    bar_height: float = 80
    bar_gap: float = 10
    bar_colors: list[ice.Color] = field(default_factory=lambda: [ice.Color.from_hex("#b2bec3")])
    hatched_color: ice.Color = ice.Color.from_hex("#d63031")
    line_width: float = 2
    label_gap: float = 10
    label_font_size: float = 13
    label_font_family: str = "Fira Mono"
    line_overflow: float = 10
    ellipses: bool = True
    ellipses_gap: float = 20
    arrow_gap: float = 2
    min_height: float = 0.05
    use_tex: bool = False
    move_scale: float = 1
    hatched_end: float = 1
    fixed_width: bool = False

    def setup(self):
        numbers = [max(number, self.min_height) for number in self.numbers]
        numbers_changed = (
            [max(number, self.min_height) for number in self.numbers_changed]
            if self.numbers_changed is not None
            else None
        )
        bars = [
            HatchedRectangle(
                ice.Bounds.from_size(self.bar_height * number, self.bar_width + 2 * 2),
                border_position=ice.BorderPosition.INSIDE,
                fill_color=self.bar_colors[i % len(self.bar_colors)],
                border_color=self.bar_colors[i % len(self.bar_colors)],
                border_thickness=2,
                border_radius=(0, 5, 5, 0),
            )
            for i, number in enumerate(numbers)
        ]
        if numbers_changed is not None:
            assert len(self.numbers) == len(self.numbers_changed)

            bars_ghost = [
                HatchedRectangle(
                    ice.Bounds.from_size(
                        self.bar_height * number,
                        self.bar_width,
                    ),
                    fill_color=self.hatched_color,
                    border_color=self.hatched_color,
                    border_thickness=2,
                    border_radius=(0, 5, 5, 0),
                    hatched=True,
                    border_position=ice.BorderPosition.OUTSIDE,
                    hatched_angle=-45,
                    hatched_spacing=5,
                    partial_end=self.hatched_end,
                )
                for number in numbers_changed
            ]

        bars_arranged = bars[0]
        with bars_arranged:
            for bar in bars[1:]:
                bars_arranged += bar.pad_top(self.bar_gap).relative_to(
                    bars_arranged,
                    ice.TOP_LEFT,
                    ice.BOTTOM_LEFT,
                )

        if self.numbers_changed is not None:
            with bars_arranged:
                for i, bar_ghost in enumerate(bars_ghost):
                    bars_arranged += bar_ghost.relative_to(
                        bars[i],
                        ice.MIDDLE_LEFT,
                        ice.MIDDLE_LEFT,
                    )

            # Add arrows pointing to the new values.
            with bars_arranged:
                for i, (number_before, number_after) in enumerate(
                    zip(self.numbers, self.numbers_changed)
                ):
                    if abs(number_before - number_after) < 5e-2:
                        continue

                    sx, sy = bars[i].relative_bounds.corners[ice.MIDDLE_RIGHT]
                    ex, ey = bars_ghost[i].relative_bounds.corners[ice.MIDDLE_RIGHT]

                    if number_before < number_after:
                        sx += self.arrow_gap
                        ex -= self.arrow_gap
                    else:
                        ex += self.arrow_gap
                        sx -= self.arrow_gap

                    arrow = ice.Arrow(
                        (sx, sy),
                        (ex, ey),
                        line_path_style=ice.PathStyle(
                            color=self.hatched_color, thickness=2
                        ),
                        arrow_head_style=ice.ArrowHeadStyle.FILLED_TRIANGLE,
                        head_length=3,
                    )
                    if number_before < number_after:
                        arrow_placeholder = ice.Line(
                            (sx, sy),
                            (ex, ey),
                            path_style=ice.PathStyle(color=ice.WHITE, thickness=2),
                        )
                        bars_arranged += arrow_placeholder.scale(1, 4)
                    bars_arranged += arrow

        with bars_arranged:
            sx, sy = bars_arranged.relative_bounds.corners[ice.TOP_LEFT]
            ex, ey = bars_arranged.relative_bounds.corners[ice.BOTTOM_LEFT]

            line = ice.Line(
                (sx, sy - self.line_overflow),
                (ex, ey + self.line_overflow),
                path_style=ice.PathStyle(color=ice.BLACK, thickness=self.line_width),
            )
            bars_arranged += line.move(1, 0)

        last_text = None
        with bars_arranged:
            for i, label in enumerate(self.bar_labels):
                if self.use_tex:
                    text = ice.Tex(
                        tex=f"\\wmove{{{label}}}", preamble="\\usepackage{xskak}"
                    ).scale(self.bar_width / 15 * self.move_scale * 1.8)
                else:
                    text = ice.Text(
                        label,
                        ice.FontStyle(
                            self.label_font_family, size=self.label_font_size
                        ),
                    )
                last_text = text
                bars_arranged += text.pad_right(self.label_gap).relative_to(
                    bars[i],
                    ice.MIDDLE_RIGHT,
                    ice.MIDDLE_LEFT,
                )
                prob_text = ice.Text(
                    f"{self.numbers[i]:.1%}",  # Format as percentage with 1 decimal
                    ice.FontStyle(
                        self.label_font_family, size=self.label_font_size
                    ),
                )
                bars_arranged += prob_text.pad_left(5).relative_to(
                    bars[i],
                    ice.MIDDLE_LEFT,
                    ice.MIDDLE_RIGHT,
                )

        if self.ellipses:
            ellipsis = ice.MathTex("\\ldots").scale(2)
            ellipsis = ice.Transform(child=ellipsis, rotation=90)

            with bars_arranged:
                bars_arranged += ellipsis.relative_to(
                    last_text,
                    ice.DOWN * self.ellipses_gap,
                )

        if self.fixed_width:
            rect = ice.Rectangle(
                ice.Bounds(
                    left=-70,
                    right=self.bar_height + 5,
                    top=bars_arranged.bounds.top,
                    bottom=bars_arranged.bounds.bottom,
                )
            )
            bars_arranged += rect
        self.set_child(bars_arranged)
        self.crop(self.bounds)


class WDLBar(ice.DrawableWithChild):
    """Win-Draw-Loss bar chart for displaying chess position evaluations."""

    win_prob: float
    draw_prob: float
    loss_prob: float
    bar_width: float = 30
    bar_height: float = 80
    bar_gap: float = 5
    line_width: float = 2
    label_gap: float = 10
    label_font_size: float = 13
    label_font_family: str = "Fira Mono"
    line_overflow: float = 10

    def setup(self):
        import leela_interp.tools.figure_helpers as fh

        # Colors: Win=Green, Draw=Grey, Loss=Red
        colors = [
            ice.Color.from_hex(fh.COLORS[0]),  # Green for win
            ice.Color.from_hex(fh.COLORS[3]),  # Grey for draw
            ice.Color.from_hex(fh.COLORS[2]),  # Red for loss
        ]

        probs = [self.win_prob, self.draw_prob, self.loss_prob]
        labels = ["Win", "Draw", "Loss"]

        # Create bars (matching PolicyBarWithColors style - rounded on right side only)
        bars = [
            ice.Rectangle(
                ice.Bounds.from_size(self.bar_height * prob, self.bar_width),
                fill_color=color,
                border_color=color,
                border_thickness=2,
                border_radius=(0, 5),  # Only round the right side (rx=0, ry=5)
            )
            for prob, color in zip(probs, colors)
        ]

        # Arrange bars vertically
        bars_arranged = bars[0]
        with bars_arranged:
            for bar in bars[1:]:
                bars_arranged += bar.pad_top(self.bar_gap).relative_to(
                    bars_arranged,
                    ice.TOP_LEFT,
                    ice.BOTTOM_LEFT,
                )

        # Add vertical line on the left
        with bars_arranged:
            sx, sy = bars_arranged.relative_bounds.corners[ice.TOP_LEFT]
            ex, ey = bars_arranged.relative_bounds.corners[ice.BOTTOM_LEFT]

            line = ice.Line(
                (sx, sy - self.line_overflow),
                (ex, ey + self.line_overflow),
                path_style=ice.PathStyle(color=ice.BLACK, thickness=self.line_width),
            )
            bars_arranged += line.move(1, 0)

        # Add labels and percentages
        with bars_arranged:
            for i, (label, prob) in enumerate(zip(labels, probs)):
                # Label on the right
                label_text = ice.Text(
                    label,
                    ice.FontStyle(self.label_font_family, size=self.label_font_size),
                )
                bars_arranged += label_text.pad_right(self.label_gap).relative_to(
                    bars[i],
                    ice.MIDDLE_RIGHT,
                    ice.MIDDLE_LEFT,
                )

                # Percentage on the left (inside bar)
                prob_text = ice.Text(
                    f"{prob:.1%}",
                    ice.FontStyle(self.label_font_family, size=self.label_font_size),
                )
                bars_arranged += prob_text.pad_left(5).relative_to(
                    bars[i],
                    ice.MIDDLE_LEFT,
                    ice.MIDDLE_RIGHT,
                )

        self.set_child(bars_arranged)
        

# =========================================================================
# Layer-wise case-study figures and tables (Appendices H to K)
# =========================================================================

GRID_MOVE_COLORS = [ice.Color.from_hex(fh.COLORS[2]), ice.Color.from_hex(fh.COLORS[0]), ice.Color.from_hex(fh.COLORS[1])]


def grid_arrows(policy_as_dict, k=3):
    """Arrows for the top-k moves, colored red, green, blue, with alpha from 0.5 (k-th) to 1 (top)."""
    top_moves = sorted(policy_as_dict.items(), key=lambda x: x[1], reverse=True)[:k]
    arrows = {}
    if not top_moves:
        return arrows
    max_prob = top_moves[0][1]
    min_prob = top_moves[-1][1] if len(top_moves) > 1 else max_prob
    for i, (move_uci, prob) in enumerate(top_moves):
        frac = (prob - min_prob) / (max_prob - min_prob) if max_prob > min_prob else 1.0
        alpha = 0.5 + 0.5 * frac
        base_color = GRID_MOVE_COLORS[i % len(GRID_MOVE_COLORS)]
        arrows[move_uci] = alpha_hex(base_color.to_hex(), alpha)
    return arrows


def layer_title(layer_idx):
    if layer_idx == 0:
        return "Input Encoding"
    elif layer_idx == 15:
        return "Full Model"
    else:
        return f"Layer {layer_idx - 1}"


def layer_grid_figure(results):
    """4 x 4 grid of the board with the top-3 moves at every lens index; results is multi_layer_lens output."""
    layers = results[0]['layers']
    layer_plots = []
    for i in sorted(layers.keys()):
        layer = layers[i]
        board_plot = layer['board'].plot(
            arrows=grid_arrows(layer['policy_as_dict'], k=3),
            show_lastmove=False
        )
        label = ice.Text(
            f"{layer_title(i)}",
            ice.FontStyle("Monaco", size=40),
        ).relative_to(board_plot, ice.UP * 10)
        full_plot = (board_plot + label).crop((board_plot + label).bounds)
        layer_plots.append(full_plot)

    rows = [
        ice.Arrange(layer_plots[i:i+4], arrange_direction=ice.Arrange.Direction.HORIZONTAL, gap=20)
        for i in range(0, 16, 4)
    ]
    return ice.Arrange(rows, arrange_direction=ice.Arrange.Direction.VERTICAL, gap=30).scale(1.2)


def probability_tables(results_dict, puzzle_id):
    """The two LaTeX tables of move probabilities by layer for one puzzle (Input to Layer 6, Layer 7 to Final),
    moves ordered by their peak probability over all layers; results_dict is multi_layer_lens output."""
    board_result = results_dict[0]
    layers_data = board_result.get('layers', {})
    board_obj = board_result.get('board')
    
    layer_indices = sorted(layers_data.keys())
    split_index = len(layer_indices) // 2
    table1_indices = layer_indices[:split_index]
    table2_indices = layer_indices[split_index:]
    
    all_legal_moves_uci = [move.uci() for move in board_obj.pc_board.legal_moves]
    
    def get_max_prob_overall(move_uci):
        return max(layers_data[k].get('policy_as_dict', {}).get(move_uci, 0.0) for k in layer_indices)
    
    sorted_moves_uci = sorted(all_legal_moves_uci, key=get_max_prob_overall, reverse=True)
    
    def _generate_sub_table(table_layer_indices, caption_part, label_suffix):
        col_spec = 'l' + 'r' * len(table_layer_indices)
        final_layer_idx = max(layer_indices)
        
        latex_string = f"""\\begin{{table*}}[h!]
\\centering
\\caption{{Move probabilities by layer for puzzle \\href{{https://lichess.org/training/{puzzle_id}}}{{\\texttt{{{puzzle_id}}}}} ({caption_part})}}
\\label{{tab:puzzle_{puzzle_id}_{label_suffix}}}
\\resizebox{{\\textwidth}}{{!}}{{%
\\begin{{tabular}}{{{col_spec}}}
\\toprule
\\textbf{{Move}}"""
        
        for layer_idx in table_layer_indices:
            if layer_idx == 0:
                header = "Input"
            elif layer_idx == final_layer_idx:
                header = "Final"
            else:
                header = f"Layer {layer_idx - 1}"
            latex_string += f" & \\textbf{{{header}}}"
        latex_string += " \\\\\n\\midrule\n"
        
        for move_uci in sorted_moves_uci:
            move_san = board_obj.pc_board.san(chess.Move.from_uci(move_uci))
            latex_string += f"\\wmove{{{move_san}}}"
            for layer_idx in table_layer_indices:
                prob = layers_data[layer_idx].get('policy_as_dict', {}).get(move_uci, 0.0) * 100
                prob_r = round(prob)
                if prob_r > 0:
                    latex_string += f" & \\cellcolor{{heatmapcolor!{prob_r}!white}}{prob:.2f}\\%"
                else:
                    latex_string += f" & {prob:.2f}\\%"
            latex_string += " \\\\\n"
        
        latex_string += """\\bottomrule
\\end{tabular}%
}
\\end{table*}"""
        return latex_string
    
    caption1 = f"Part 1: Input to Layer {split_index - 2}"
    caption2 = f"Part 2: Layer {split_index - 1} to Final"
    return _generate_sub_table(table1_indices, caption1, "probs1") + "\n\n" + _generate_sub_table(table2_indices, caption2, "probs2")
