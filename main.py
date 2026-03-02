import pygame
import random
import heapq
from collections import deque


class GridSquare:
    def __init__(self, x, y, size, row, col, color=(60, 60, 60), border_color=(100, 100, 100)):
        self.rect = pygame.Rect(x, y, size, size)
        self.row = row
        self.col = col
        self.base_color = color
        self.border_color = border_color
        self.is_wall = False
        self.in_open_set = False
        self.in_closed_set = False
        self.in_path = False

    def reset_search_state(self):
        self.in_open_set = False
        self.in_closed_set = False
        self.in_path = False

    @property
    def color(self):
        if self.is_wall:
            return (20, 20, 20)
        if self.in_path:
            return (245, 210, 80)
        if self.in_closed_set:
            return (215, 130, 70)
        if self.in_open_set:
            return (80, 170, 240)
        return self.base_color

    def draw(self, surface):
        pygame.draw.rect(surface, self.color, self.rect)
        pygame.draw.rect(surface, self.border_color, self.rect, 1)


class screen:
    def __init__(self, width=800, height=600, title="Pathfinding Simulation"):
        pygame.init()
        self.width = width
        self.height = height
        self.title = title
        self.window = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption(self.title)
        self.clock = pygame.time.Clock()
        self.running = True
        self.background_color = (25, 25, 25)
        self.grid_square_size = 20
        self.grid_top = int(self.height * 0.25)
        self.wall_probability = 0.25
        self.astar_steps_per_frame = 1
        self.fps = 20
        self.algorithms = ["A*", "Dijkstra", "BFS"]
        self.selected_algorithm = "A*"
        self.grid_lookup = {}
        self.grid_rows = 0
        self.grid_cols = 0
        self.search_complete = False
        self.path_found = False
        self.search_status_text = ""
        self.search_iterator = None
        self._heap_counter = 0
        self.grid_squares = self._build_grid()
        self.start_node = None
        self.end_node = None
        self._generate_random_walls()
        self._assign_random_start_end_nodes()
        self._initialize_search()
        self.font = pygame.font.SysFont("consolas", 24)
        self.small_font = pygame.font.SysFont("consolas", 20)
        self.algorithm_buttons = self._build_algorithm_buttons()

    def _build_grid(self):
        squares = []
        grid_height = self.height - self.grid_top
        self.grid_cols = self.width // self.grid_square_size
        self.grid_rows = grid_height // self.grid_square_size

        for row in range(self.grid_rows):
            for col in range(self.grid_cols):
                x = col * self.grid_square_size
                y = self.grid_top + (row * self.grid_square_size)
                square = GridSquare(x, y, self.grid_square_size, row, col)
                squares.append(square)
                self.grid_lookup[(row, col)] = square

        return squares

    def _generate_random_walls(self):
        for square in self.grid_squares:
            square.is_wall = random.random() < self.wall_probability

    def _assign_random_start_end_nodes(self):
        open_squares = [square for square in self.grid_squares if not square.is_wall]

        # Ensure we always have enough walkable tiles to choose distinct start/end nodes.
        if len(open_squares) < 2:
            for square in self.grid_squares:
                square.is_wall = False
            open_squares = self.grid_squares[:]

        self.start_node, self.end_node = random.sample(open_squares, 2)

    def _reset_search_visuals(self):
        for square in self.grid_squares:
            square.reset_search_state()

    def _heuristic(self, first, second):
        return abs(first.row - second.row) + abs(first.col - second.col)

    def _get_neighbors(self, square):
        neighbor_positions = (
            (square.row - 1, square.col),
            (square.row + 1, square.col),
            (square.row, square.col - 1),
            (square.row, square.col + 1),
        )

        neighbors = []
        for position in neighbor_positions:
            neighbor = self.grid_lookup.get(position)
            if neighbor and not neighbor.is_wall:
                neighbors.append(neighbor)
        return neighbors

    def _build_algorithm_buttons(self):
        buttons = []
        button_width = 170
        button_height = 42
        gap = 14
        total_width = (button_width * len(self.algorithms)) + (gap * (len(self.algorithms) - 1))
        start_x = (self.width - total_width) // 2
        y = 95

        for index, name in enumerate(self.algorithms):
            x = start_x + index * (button_width + gap)
            rect = pygame.Rect(x, y, button_width, button_height)
            buttons.append((name, rect))

        return buttons

    def _initialize_search(self):
        self._reset_search_visuals()
        self.search_complete = False
        self.path_found = False
        self.search_status_text = "Searching..."
        self._heap_counter = 0
        self.came_from = {}
        if self.selected_algorithm == "A*":
            self.search_iterator = self._astar_generator()
        elif self.selected_algorithm == "Dijkstra":
            self.search_iterator = self._dijkstra_generator()
        else:
            self.search_iterator = self._bfs_generator()

    def _reconstruct_path(self):
        current = self.end_node
        while current in self.came_from:
            current = self.came_from[current]
            if current == self.start_node:
                break
            current.in_path = True

    def _astar_generator(self):
        open_heap = []
        open_set = {self.start_node}
        closed_set = set()
        g_score = {square: float("inf") for square in self.grid_squares}
        f_score = {square: float("inf") for square in self.grid_squares}

        g_score[self.start_node] = 0
        f_score[self.start_node] = self._heuristic(self.start_node, self.end_node)
        self.start_node.in_open_set = True
        heapq.heappush(open_heap, (f_score[self.start_node], self._heap_counter, self.start_node))
        self._heap_counter += 1

        while open_heap:
            _, _, current = heapq.heappop(open_heap)
            if current not in open_set:
                continue

            open_set.remove(current)
            current.in_open_set = False
            if current not in (self.start_node, self.end_node):
                current.in_closed_set = True
                closed_set.add(current)

            if current == self.end_node:
                self.search_complete = True
                self.path_found = True
                self.search_status_text = "Path found"
                self._reconstruct_path()
                return

            for neighbor in self._get_neighbors(current):
                if neighbor in closed_set:
                    continue

                tentative_g_score = g_score[current] + 1
                if tentative_g_score < g_score[neighbor]:
                    self.came_from[neighbor] = current
                    g_score[neighbor] = tentative_g_score
                    f_score[neighbor] = tentative_g_score + self._heuristic(neighbor, self.end_node)
                    heapq.heappush(open_heap, (f_score[neighbor], self._heap_counter, neighbor))
                    self._heap_counter += 1

                    if neighbor not in open_set:
                        open_set.add(neighbor)
                        if neighbor not in (self.start_node, self.end_node):
                            neighbor.in_open_set = True

            yield

        self.search_complete = True
        self.path_found = False
        self.search_status_text = "No path found"

    def _dijkstra_generator(self):
        open_heap = []
        open_set = {self.start_node}
        closed_set = set()
        distance = {square: float("inf") for square in self.grid_squares}

        distance[self.start_node] = 0
        self.start_node.in_open_set = True
        heapq.heappush(open_heap, (0, self._heap_counter, self.start_node))
        self._heap_counter += 1

        while open_heap:
            _, _, current = heapq.heappop(open_heap)
            if current in closed_set:
                continue
            open_set.discard(current)
            current.in_open_set = False

            if current not in (self.start_node, self.end_node):
                current.in_closed_set = True
                closed_set.add(current)

            if current == self.end_node:
                self.search_complete = True
                self.path_found = True
                self.search_status_text = "Path found"
                self._reconstruct_path()
                return

            for neighbor in self._get_neighbors(current):
                if neighbor in closed_set:
                    continue

                candidate_distance = distance[current] + 1
                if candidate_distance < distance[neighbor]:
                    distance[neighbor] = candidate_distance
                    self.came_from[neighbor] = current
                    heapq.heappush(open_heap, (candidate_distance, self._heap_counter, neighbor))
                    self._heap_counter += 1

                    if neighbor not in open_set:
                        open_set.add(neighbor)
                        if neighbor not in (self.start_node, self.end_node):
                            neighbor.in_open_set = True

            yield

        self.search_complete = True
        self.path_found = False
        self.search_status_text = "No path found"

    def _bfs_generator(self):
        frontier = deque([self.start_node])
        discovered = {self.start_node}
        closed_set = set()
        self.start_node.in_open_set = True

        while frontier:
            current = frontier.popleft()
            current.in_open_set = False

            if current not in (self.start_node, self.end_node):
                current.in_closed_set = True
                closed_set.add(current)

            if current == self.end_node:
                self.search_complete = True
                self.path_found = True
                self.search_status_text = "Path found"
                self._reconstruct_path()
                return

            for neighbor in self._get_neighbors(current):
                if neighbor in discovered or neighbor in closed_set:
                    continue

                discovered.add(neighbor)
                self.came_from[neighbor] = current
                frontier.append(neighbor)
                if neighbor not in (self.start_node, self.end_node):
                    neighbor.in_open_set = True

            yield

        self.search_complete = True
        self.path_found = False
        self.search_status_text = "No path found"

    def _advance_search(self):
        if self.search_complete:
            return

        for _ in range(self.astar_steps_per_frame):
            try:
                next(self.search_iterator)
            except StopIteration:
                self.search_complete = True
                return

    def _draw(self):
        self.window.fill(self.background_color)
        for square in self.grid_squares:
            square.draw(self.window)

        if self.start_node:
            pygame.draw.rect(self.window, (30, 180, 80), self.start_node.rect)
            pygame.draw.rect(self.window, self.start_node.border_color, self.start_node.rect, 1)
        if self.end_node:
            pygame.draw.rect(self.window, (210, 60, 60), self.end_node.rect)
            pygame.draw.rect(self.window, self.end_node.border_color, self.end_node.rect, 1)

        for name, rect in self.algorithm_buttons:
            is_selected = name == self.selected_algorithm
            fill_color = (65, 145, 220) if is_selected else (45, 45, 45)
            border_color = (190, 220, 250) if is_selected else (125, 125, 125)
            text_color = (240, 240, 240)
            pygame.draw.rect(self.window, fill_color, rect, border_radius=6)
            pygame.draw.rect(self.window, border_color, rect, 2, border_radius=6)
            label_surface = self.small_font.render(name, True, text_color)
            label_rect = label_surface.get_rect(center=rect.center)
            self.window.blit(label_surface, label_rect)

        status_surface = self.font.render(
            f"{self.selected_algorithm}: {self.search_status_text}", True, (230, 230, 230)
        )
        self.window.blit(status_surface, (20, 20))
        hint_surface = self.small_font.render(
            "Press R to regenerate walls/start/end | Click a button to change algorithm",
            True,
            (200, 200, 200),
        )
        self.window.blit(hint_surface, (20, 55))

        pygame.display.flip()

    def _set_algorithm(self, name):
        if name not in self.algorithms:
            return
        self.selected_algorithm = name
        self._initialize_search()

    def run(self):
        while self.running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                    self._generate_random_walls()
                    self._assign_random_start_end_nodes()
                    self._initialize_search()
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_1:
                    self._set_algorithm("A*")
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_2:
                    self._set_algorithm("Dijkstra")
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_3:
                    self._set_algorithm("BFS")
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    for name, rect in self.algorithm_buttons:
                        if rect.collidepoint(event.pos):
                            self._set_algorithm(name)
                            break

            self._advance_search()
            self._draw()
            self.clock.tick(self.fps)

        pygame.quit()


if __name__ == "__main__":
    app = screen()
    app.run()
