import copy
import random
import rotate_matrix

class Tetris(object):
    Figures = [
        [[1,1,1,1],[0,1,2,3],4],#I  0
        [[0,0,1,1],[0,1,0,1],2],#o  1
        [[0,0,1,2],[0,1,1,1],3],#l  2
        [[0,1,2,2],[1,1,1,0],3],#rl 3
        [[0,1,1,2],[0,0,1,1],3],#s  4
        [[0,1,1,2],[1,1,0,0],3],#rs 5
        [[0,1,1,1],[1,0,1,2],3] #t   6
        ]

    figposx = 0
    figposy = 4

    def __init__(self, _height, _width, _score = 0):
        self.height = _height
        self.width = _width
        self.state = "Start"
        self.score = _score
        self.field_empty = []
        self.field = []
        self.score = _score

        for i in range(_height):
            new_line = []
            for j in range(_width):
                new_line.append(0)
            self.field_empty.append(new_line)
        self.wipe()

    def wipe(self):
        self.field = copy.deepcopy(self.field_empty)
        self.create_block()
        self.score = 0

    def get_view(self):
        tmp =  copy.deepcopy(self.field)
        r = 0
        for row in self.figure:
            col=0
            for value in row:
                if value != 0:
                    tmp[r+self.figposx][col+self.figposy]=value
                col= col + 1
            r=r+1
        return tmp

    def add_figure(self):
        r = 0
        for row in self.figure:
            col=0
            for value in row:
                if value != 0:
                    self.field[r+self.figposx][col+self.figposy]=value
                col= col + 1
            r=r+1

    def create_block(self):
        self.figposx = 0
        self.figposy = 4
        self.figure = []
        self.dings = random.randint(0,len(self.Figures)-1)
        fig_tmp = self.Figures[self.dings]
        self.lenght = fig_tmp[2]
        for i in range(self.lenght):
            new_line = []
            for j in range(self.lenght):
                new_line.append(0)
            self.figure.append(new_line)
        for i in range(4):
            x = fig_tmp[0][i]
            y = fig_tmp[1][i]
            self.figure[x][y] = self.dings+1

    def Collision(self):
        # Prueft nur, ob die Figur an der aktuellen Position mit Rand,
        # Boden oder liegenden Bloecken kollidiert. Keine Seiteneffekte.
        for r, row in enumerate(self.figure):
            for col, value in enumerate(row):
                if value == 0:
                    continue
                x = r + self.figposx
                y = col + self.figposy
                if y < 0 or y >= self.width:
                    return True
                if x < 0 or x >= self.height:
                    return True
                if self.field[x][y] != 0:
                    return True
        return False

    def turn_block(self):
        # Drehen mit einfachem Wall-Kick: Passt die gedrehte Figur nicht,
        # wird sie seitlich verschoben. Klappt nichts, wird die Drehung
        # zurueckgenommen.
        old_figure = self.figure
        old_posy = self.figposy
        self.figure = rotate_matrix.clockwise(self.figure)
        for offset in (0, -1, 1, -2, 2):
            self.figposy = old_posy + offset
            if not self.Collision():
                return True
        self.figure = old_figure
        self.figposy = old_posy
        return False

    def shift_left(self):
        self.figposy -= 1
        if self.Collision():
            self.figposy +=1

    def shift_right(self):
        self.figposy += 1
        if self.Collision():
            self.figposy -=1

    def shift_down(self):
        self.figposx += 1
        while self.Collision():
            self.figposx -= 1

    def shift_up(self):
        self.figposx -= 1

    def check_rows(self):
        # Volle Reihen entfernen und oben leere Reihen nachschieben.
        remaining = [row for row in self.field if any(v == 0 for v in row)]
        del_line = self.height - len(remaining)
        self.field = [[0] * self.width for _ in range(del_line)] + remaining
        self.score += del_line * self.width
        if del_line == 4:
            self.score += self.width
        return del_line

    def count_holes(self):
        # Leere Zellen, ueber denen in derselben Spalte ein Block liegt.
        holes = 0
        for j in range(self.width):
            covered = False
            for i in range(self.height):
                if self.field[i][j] != 0:
                    covered = True
                elif covered:
                    holes += 1
        return holes

    def game_step(self):
        self.lines_cleared = 0
        self.figure_locked = False
        self.figposx += 1
        if self.Collision():
            self.figposx -= 1
            self.add_figure()
            self.figure_locked = True
            self.lines_cleared = self.check_rows()
            if self.figposx <= 0:
                return True
            self.create_block()
            if self.Collision():
                # Neue Figur passt nicht mehr aufs Feld: Game Over
                return True
        return False

    # Gewichte fuer die Belohnung in AI_step
    REWARD_LINES = [0, 10, 30, 60, 100]  # 0..4 geloeschte Reihen
    REWARD_GAME_OVER = -20
    REWARD_PER_NEW_HOLE = -2
    MAX_HOLES_PENALIZED = 10  # deckelt die Strafe pro Figur

    def AI_step(self, action):
        if action == [1,0,0,0]:
            self.shift_left()
        if action == [0,1,0,0]:
            self.turn_block()
        if action == [0,0,1,0]:
            self.shift_right()
        holes_before = self.count_holes()
        done = self.game_step()
        reward = 0
        if self.figure_locked:
            reward += self.REWARD_LINES[min(self.lines_cleared, 4)]
            new_holes = self.count_holes() - holes_before
            if new_holes > 0:
                reward += self.REWARD_PER_NEW_HOLE * min(new_holes, self.MAX_HOLES_PENALIZED)
        if done:
            reward += self.REWARD_GAME_OVER
        score = self.score
        return reward, done, score
