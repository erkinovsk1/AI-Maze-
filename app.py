import streamlit as st
import numpy as np
import pandas as pd
import random
import time

st.set_page_config(page_title="RL Master", layout="centered")

SIZE = 5


class MazeGame:
    def __init__(self):
        self.grid_size = SIZE
        self.start_pos = (0, 0)
        self.goal_pos = (4, 4)
        self.traps = [(1, 1), (3, 2), (4, 2), (1, 3)]
        self.bonuses = [(0, 4), (4, 0)]
        # Состояний теперь (25 клеток * 4 комбинации бонусов)
        self.q_table = np.zeros(((SIZE * SIZE) * 4, 4))
        self.table_rows = []

    def get_state(self, pos, mask):
        return (pos[0] * self.grid_size + pos[1]) + (mask * 25)

    def step(self, pos, mask, action):
        x, y = pos
        if action == 0:
            x = max(0, x - 1)
        elif action == 1:
            x = min(SIZE - 1, x + 1)
        elif action == 2:
            y = max(0, y - 1)
        elif action == 3:
            y = min(SIZE - 1, y + 1)

        new_pos = (x, y)
        new_mask = mask
        reward = -1  # Умеренный штраф за каждый шаг, чтобы не крутился на месте
        done = False

        # ЛОГИКА БОНУСОВ
        if new_pos in self.bonuses:
            b_idx = self.bonuses.index(new_pos)
            if not (mask & (1 << b_idx)):
                reward = 2000  # Огромный куш
                new_mask |= (1 << b_idx)

        # ЛОГИКА ФИНИША (Только если маска == 3, т.е. собрано 2 бонуса)
        if new_pos == self.goal_pos:
            if new_mask == 3:
                reward = 5000  # Победа!
                done = True
            else:
                reward = -10  # Рано пришел на финиш — получи штраф

        # ЛОГИКА СМЕРТИ
        elif new_pos in self.traps:
            reward = -2000
            done = True

        return new_pos, new_mask, reward, done


if 'game' not in st.session_state:
    st.session_state.game = MazeGame()
    st.session_state.trained = False

st.title("🤖 RL Collector")

if st.button("🚀 Обучить (Гарантированный сбор)"):
    game = st.session_state.game
    game.q_table.fill(0)
    game.table_rows = []

    header = f"{'Эпизод':<10} | {'Ср. Награда':<15} | {'Epsilon':<10}"
    game.table_rows.extend([header, "-" * 45])

    alpha, gamma = 0.2, 0.99
    epsilon, decay = 1.0, 0.9998
    batch_rewards = []

    progress_bar = st.progress(0)
    total_eps = 25000

    for i in range(total_eps + 1):
        pos, mask, done = game.start_pos, 0, False
        total_reward = 0
        steps = 0
        while not done and steps < 150:
            s = game.get_state(pos, mask)
            if random.random() < epsilon:
                a = random.randint(0, 3)
            else:
                a = np.argmax(game.q_table[s])

            next_p, next_m, r, done = game.step(pos, mask, a)
            next_s = game.get_state(next_p, next_m)

            # Стандартное уравнение Беллмана
            game.q_table[s, a] += alpha * (r + gamma * np.max(game.q_table[next_s]) - game.q_table[s, a])

            pos, mask, total_reward = next_p, next_m, total_reward + r
            steps += 1

        batch_rewards.append(total_reward)
        epsilon = max(0.01, epsilon * decay)

        if i > 0 and i % 2500 == 0:
            avg_r = sum(batch_rewards) / len(batch_rewards)
            game.table_rows.append(f"{i:<10} | {avg_r:<15.2f} | {epsilon:<10.3f}")
            progress_bar.progress(i / total_eps)
            batch_rewards = []

    st.session_state.trained = True
    st.success("Обучение окончено. Теперь он не сможет финишировать без бонусов!")

if st.session_state.trained:
    if st.button("▶️ Показать проход"):
        game = st.session_state.game
        pos, mask, score, done = game.start_pos, 0, 0, False
        game_view = st.empty()

        while not done:
            grid = np.full((SIZE, SIZE), "⬜")
            for t in game.traps: grid[t] = "💀"
            for b_idx, b in enumerate(game.bonuses):
                if not (mask & (1 << b_idx)): grid[b] = "💰"
            grid[game.goal_pos] = "🏁"
            grid[pos] = "🤖"
            game_view.table(pd.DataFrame(grid))

            s = game.get_state(pos, mask)
            action = np.argmax(game.q_table[s])
            pos, mask, reward, done = game.step(pos, mask, action)
            score += reward
            time.sleep(0.3)
            if score < -5000: break  # Защита от бесконечного цикла

        st.write(f"**Итоговый результат:** {round(score, 1)}")

    st.divider()
    st.subheader("📊 Лог обучения")
    st.code("\n".join(st.session_state.game.table_rows), language='text')

    # --- СЕКЦИЯ ОТОБРАЖЕНИЯ ГРАФИКА ---
    st.divider()  # Визуальная черта для отделения
    st.subheader("📈 График процесса обучения")

    # Укажи здесь свой путь к файлу
    path_to_graph = "graph.png"

    try:
        st.image(path_to_graph, caption="Анализ обучения агента", use_container_width=True)
    except Exception as e:
        st.error(f"Не удалось загрузить график: {e}")
        st.info("graph.png")