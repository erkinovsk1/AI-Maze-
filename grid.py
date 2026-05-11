import pygame
import numpy as np
import random
import time
import matplotlib.pyplot as plt

SIZE = 5
CELL_SIZE = 100
WIDTH = SIZE * CELL_SIZE
HEIGHT = SIZE * CELL_SIZE

COLOR_BG = (30, 30, 30)
COLOR_WALL = (50, 50, 50)
COLOR_AGENT = (0, 150, 255)
COLOR_GOAL = (0, 255, 100)
COLOR_TRAP = (255, 50, 50)
COLOR_BONUS = (255, 200, 0)
COLOR_TEXT = (255, 255, 255)


class MazeGame:
    def __init__(self):
        self.grid_size = SIZE
        self.start_pos = (0, 0)
        self.goal_pos = (4, 4)
        self.traps = [(1, 1), (3, 2), (4, 2), (1, 3)]
        self.bonuses = [(0, 4), (4, 0)]
        self.q_table = np.zeros(((SIZE * SIZE) * (2 ** len(self.bonuses)), 4))
        self.history = []

    def get_state(self, pos, mask):
        return (pos[0] * self.grid_size + pos[1]) + (mask * (self.grid_size ** 2))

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
        reward = -1
        done = False

        if new_pos == self.goal_pos:
            reward = 1000
            done = True
        elif new_pos in self.traps:
            reward = -250
            done = True
        elif new_pos in self.bonuses:
            b_idx = self.bonuses.index(new_pos)
            if not (mask & (1 << b_idx)):
                reward = 500
                new_mask |= (1 << b_idx)

        return new_pos, new_mask, reward, done

    def train(self, eps=15000):
        print(f"{'Эпизод':<10} | {'Средняя Награда':<15} | {'Epsilon':<10}")
        print("-" * 45)

        alpha, gamma = 0.1, 0.99
        epsilon = 1.0
        decay = 0.9997

        batch_rewards = []

        for i in range(eps):
            pos, mask, done = self.start_pos, 0, False
            total_reward = 0

            while not done:
                s = self.get_state(pos, mask)
                if random.random() < epsilon:
                    a = random.randint(0, 3)
                else:
                    a = np.argmax(self.q_table[s])

                next_p, next_m, r, done = self.step(pos, mask, a)
                next_s = self.get_state(next_p, next_m)

                # Обновление Q-значения
                self.q_table[s, a] += alpha * (r + gamma * np.max(self.q_table[next_s]) - self.q_table[s, a])

                pos, mask = next_p, next_m
                total_reward += r

            self.history.append(total_reward)
            batch_rewards.append(total_reward)
            epsilon = max(0.01, epsilon * decay)

            if i > 0 and i % 1500 == 0:
                avg_r = sum(batch_rewards) / len(batch_rewards)
                print(f"{i:<10} | {avg_r:<15.2f} | {epsilon:<10.3f}")
                batch_rewards = []

        print("-" * 45)
        print("Обучение завершено!\n")

    def plot_progress(self):
        plt.figure(figsize=(10, 5))
        avg_range = 100
        smoothed_rewards = [np.mean(self.history[max(0, i - avg_range):i + 1]) for i in range(len(self.history))]

        plt.plot(self.history, alpha=0.3, color='gray', label='Награда за эпизод')
        plt.plot(smoothed_rewards, color='blue', label='Средняя награда (сглажено)')
        plt.title('Прогресс обучения агента')
        plt.xlabel('Эпизод')
        plt.ylabel('Суммарная награда')
        plt.legend()
        plt.grid(True)
        plt.savefig('graph')
        plt.show()


def draw_maze(screen, game, agent_pos, collected_mask, score):
    screen.fill(COLOR_BG)
    for x in range(SIZE):
        for y in range(SIZE):
            rect = pygame.Rect(y * CELL_SIZE, x * CELL_SIZE, CELL_SIZE, CELL_SIZE)
            pygame.draw.rect(screen, COLOR_WALL, rect, 1)
            pos = (x, y)
            if pos == game.goal_pos:
                pygame.draw.circle(screen, COLOR_GOAL, rect.center, 30)
            elif pos in game.traps:
                pygame.draw.rect(screen, COLOR_TRAP, rect.inflate(-40, -40))
            elif pos in game.bonuses:
                b_idx = game.bonuses.index(pos)
                if not (collected_mask & (1 << b_idx)):
                    pygame.draw.polygon(screen, COLOR_BONUS, [
                        (rect.centerx, rect.top + 20), (rect.left + 20, rect.bottom - 20),
                        (rect.right - 20, rect.bottom - 20)
                    ])

    agent_rect = pygame.Rect(agent_pos[1] * CELL_SIZE, agent_pos[0] * CELL_SIZE, CELL_SIZE, CELL_SIZE)
    pygame.draw.ellipse(screen, COLOR_AGENT, agent_rect.inflate(-20, -20))
    font = pygame.font.SysFont('Arial', 24)
    img = font.render(f'Score: {score}', True, COLOR_TEXT)
    screen.blit(img, (10, 10))
    pygame.display.flip()


def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("RL Grid World: Progress Stats")

    game = MazeGame()
    game.train(15000)

    print("Запуск визуализации... Закройте окно Pygame, чтобы увидеть график прогресса.")

    running = True
    while running:
        pos, mask, score, done = game.start_pos, 0, 0, False
        while not done and running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

            draw_maze(screen, game, pos, mask, score)
            time.sleep(0.15)

            s = game.get_state(pos, mask)
            action = np.argmax(game.q_table[s])
            pos, mask, reward, done = game.step(pos, mask, action)
            score += reward

        if running:
            time.sleep(1)

    pygame.quit()

    game.plot_progress()


if __name__ == "__main__":
    main()