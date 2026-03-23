# fps.py - Sign Recognition Logic (Tkinter-free)
# Used by Streamlit app to process frames and predict signs

import numpy as np
import math
import cv2
from keras.models import load_model
from cvzone.HandTrackingModule import HandDetector
from string import ascii_uppercase
import enchant

# ── Globals (loaded once) ────────────────────────────────────────────────────
_model = None
_hd = None
_hd2 = None
_ddd = None
offset = 29

def _load_resources():
    global _model, _hd, _hd2, _ddd
    if _model is None:
        _model = load_model('cnn8grps_rad1_model.h5')
    if _hd is None:
        _hd = HandDetector(maxHands=1)
    if _hd2 is None:
        _hd2 = HandDetector(maxHands=1)
    if _ddd is None:
        _ddd = enchant.Dict("en-US")

# ── State (persisted across frames within a session) ─────────────────────────
class SignState:
    def __init__(self):
        self.str = " "
        self.word = " "
        self.current_symbol = ""
        self.prev_char = ""
        self.count = -1
        self.ten_prev_char = [" "] * 10
        self.pts = []
        self.ct = {"blank": 0}
        for c in ascii_uppercase:
            self.ct[c] = 0
        self.word1 = self.word2 = self.word3 = self.word4 = " "
        self.skeleton_frame = None   # white skeleton image (400x400 RGB)

    def get_suggestions(self):
        return [self.word1, self.word2, self.word3, self.word4]


def distance(x, y):
    return math.sqrt(((x[0] - y[0]) ** 2) + ((x[1] - y[1]) ** 2))


def predict(white, pts, model):
    """Run the CNN + hand-geometry model and return predicted character."""
    img = white.reshape(1, 400, 400, 3)
    prob = np.array(model.predict(img)[0], dtype='float32')
    ch1 = np.argmax(prob, axis=0); prob[ch1] = 0
    ch2 = np.argmax(prob, axis=0); prob[ch2] = 0
    ch3 = np.argmax(prob, axis=0)

    pl = [ch1, ch2]

    # ── 8-group conditions (unchanged from original) ──────────────────────
    l = [[5,2],[5,3],[3,5],[3,6],[3,0],[3,2],[6,4],[6,1],[6,2],[6,6],[6,7],[6,0],[6,5],
         [4,1],[1,0],[1,1],[6,3],[1,6],[5,6],[5,1],[4,5],[1,4],[1,5],[2,0],[2,6],[4,6],
         [1,0],[5,7],[1,6],[6,1],[7,6],[2,5],[7,1],[5,4],[7,0],[7,5],[7,2]]
    if pl in l:
        if (pts[6][1]<pts[8][1] and pts[10][1]<pts[12][1] and pts[14][1]<pts[16][1] and pts[18][1]<pts[20][1]):
            ch1=0

    l=[[2,2],[2,1]]
    if pl in l:
        if pts[5][0]<pts[4][0]: ch1=0

    l=[[0,0],[0,6],[0,2],[0,5],[0,1],[0,7],[5,2],[7,6],[7,1]]
    pl=[ch1,ch2]
    if pl in l:
        if (pts[0][0]>pts[8][0] and pts[0][0]>pts[4][0] and pts[0][0]>pts[12][0] and
                pts[0][0]>pts[16][0] and pts[0][0]>pts[20][0]) and pts[5][0]>pts[4][0]:
            ch1=2

    l=[[6,0],[6,6],[6,2]]
    pl=[ch1,ch2]
    if pl in l:
        if distance(pts[8],pts[16])<52: ch1=2

    l=[[1,4],[1,5],[1,6],[1,3],[1,0]]
    pl=[ch1,ch2]
    if pl in l:
        if (pts[6][1]>pts[8][1] and pts[14][1]<pts[16][1] and pts[18][1]<pts[20][1] and
                pts[0][0]<pts[8][0] and pts[0][0]<pts[12][0] and pts[0][0]<pts[16][0] and pts[0][0]<pts[20][0]):
            ch1=3

    l=[[4,6],[4,1],[4,5],[4,3],[4,7]]
    pl=[ch1,ch2]
    if pl in l:
        if pts[4][0]>pts[0][0]: ch1=3

    l=[[5,3],[5,0],[5,7],[5,4],[5,2],[5,1],[5,5]]
    pl=[ch1,ch2]
    if pl in l:
        if pts[2][1]+15<pts[16][1]: ch1=3

    l=[[6,4],[6,1],[6,2]]
    pl=[ch1,ch2]
    if pl in l:
        if distance(pts[4],pts[11])>55: ch1=4

    l=[[1,4],[1,6],[1,1]]
    pl=[ch1,ch2]
    if pl in l:
        if (distance(pts[4],pts[11])>50) and (pts[6][1]>pts[8][1] and pts[10][1]<pts[12][1] and pts[14][1]<pts[16][1] and pts[18][1]<pts[20][1]):
            ch1=4

    l=[[3,6],[3,4]]
    pl=[ch1,ch2]
    if pl in l:
        if pts[4][0]<pts[0][0]: ch1=4

    l=[[2,2],[2,5],[2,4]]
    pl=[ch1,ch2]
    if pl in l:
        if pts[1][0]<pts[12][0]: ch1=4

    l=[[3,6],[3,5],[3,4]]
    pl=[ch1,ch2]
    if pl in l:
        if (pts[6][1]>pts[8][1] and pts[10][1]<pts[12][1] and pts[14][1]<pts[16][1] and pts[18][1]<pts[20][1]) and pts[4][1]>pts[10][1]:
            ch1=5

    l=[[3,2],[3,1],[3,6]]
    pl=[ch1,ch2]
    if pl in l:
        if pts[4][1]+17>pts[8][1] and pts[4][1]+17>pts[12][1] and pts[4][1]+17>pts[16][1] and pts[4][1]+17>pts[20][1]:
            ch1=5

    l=[[4,4],[4,5],[4,2],[7,5],[7,6],[7,0]]
    pl=[ch1,ch2]
    if pl in l:
        if pts[4][0]>pts[0][0]: ch1=5

    l=[[0,2],[0,6],[0,1],[0,5],[0,0],[0,7],[0,4],[0,3],[2,7]]
    pl=[ch1,ch2]
    if pl in l:
        if pts[0][0]<pts[8][0] and pts[0][0]<pts[12][0] and pts[0][0]<pts[16][0] and pts[0][0]<pts[20][0]:
            ch1=5

    l=[[5,7],[5,2],[5,6]]
    pl=[ch1,ch2]
    if pl in l:
        if pts[3][0]<pts[0][0]: ch1=7

    l=[[4,6],[4,2],[4,4],[4,1],[4,5],[4,7]]
    pl=[ch1,ch2]
    if pl in l:
        if pts[6][1]<pts[8][1]: ch1=7

    l=[[6,7],[0,7],[0,1],[0,0],[6,4],[6,6],[6,5],[6,1]]
    pl=[ch1,ch2]
    if pl in l:
        if pts[18][1]>pts[20][1]: ch1=7

    l=[[0,4],[0,2],[0,3],[0,1],[0,6]]
    pl=[ch1,ch2]
    if pl in l:
        if pts[5][0]>pts[16][0]: ch1=6

    l=[[7,2]]
    pl=[ch1,ch2]
    if pl in l:
        if pts[18][1]<pts[20][1] and pts[8][1]<pts[10][1]: ch1=6

    l=[[2,1],[2,2],[2,6],[2,7],[2,0]]
    pl=[ch1,ch2]
    if pl in l:
        if distance(pts[8],pts[16])>50: ch1=6

    l=[[4,6],[4,2],[4,1],[4,4]]
    pl=[ch1,ch2]
    if pl in l:
        if distance(pts[4],pts[11])<60: ch1=6

    l=[[1,4],[1,6],[1,0],[1,2]]
    pl=[ch1,ch2]
    if pl in l:
        if pts[5][0]-pts[4][0]-15>0: ch1=6

    l=[[5,0],[5,1],[5,4],[5,5],[5,6],[6,1],[7,6],[0,2],[7,1],[7,4],[6,6],[7,2],[5,0],[6,3],[6,4],[7,5],[7,2]]
    pl=[ch1,ch2]
    if pl in l:
        if (pts[6][1]>pts[8][1] and pts[10][1]>pts[12][1] and pts[14][1]>pts[16][1] and pts[18][1]>pts[20][1]):
            ch1=1

    l=[[6,1],[6,0],[0,3],[6,4],[2,2],[0,6],[6,2],[7,6],[4,6],[4,1],[4,2],[0,2],[7,1],[7,4],[6,6],[7,2],[7,5],[7,2]]
    pl=[ch1,ch2]
    if pl in l:
        if (pts[6][1]<pts[8][1] and pts[10][1]>pts[12][1] and pts[14][1]>pts[16][1] and pts[18][1]>pts[20][1]):
            ch1=1

    l=[[6,1],[6,0],[4,2],[4,1],[4,6],[4,4]]
    pl=[ch1,ch2]
    if pl in l:
        if (pts[10][1]>pts[12][1] and pts[14][1]>pts[16][1] and pts[18][1]>pts[20][1]):
            ch1=1

    l=[[5,0],[3,4],[3,0],[3,1],[3,5],[5,5],[5,4],[5,1],[7,6]]
    pl=[ch1,ch2]
    if pl in l:
        if ((pts[6][1]>pts[8][1] and pts[10][1]<pts[12][1] and pts[14][1]<pts[16][1] and pts[18][1]<pts[20][1]) and
                (pts[2][0]<pts[0][0]) and pts[4][1]>pts[14][1]):
            ch1=1

    l=[[4,1],[4,2],[4,4]]
    pl=[ch1,ch2]
    if pl in l:
        if (distance(pts[4],pts[11])<50) and (pts[6][1]>pts[8][1] and pts[10][1]<pts[12][1] and pts[14][1]<pts[16][1] and pts[18][1]<pts[20][1]):
            ch1=1

    l=[[3,4],[3,0],[3,1],[3,5],[3,6]]
    pl=[ch1,ch2]
    if pl in l:
        if ((pts[6][1]>pts[8][1] and pts[10][1]<pts[12][1] and pts[14][1]<pts[16][1] and pts[18][1]<pts[20][1]) and
                (pts[2][0]<pts[0][0]) and pts[14][1]<pts[4][1]):
            ch1=1

    l=[[6,6],[6,4],[6,1],[6,2]]
    pl=[ch1,ch2]
    if pl in l:
        if pts[5][0]-pts[4][0]-15<0: ch1=1

    l=[[5,4],[5,5],[5,1],[0,3],[0,7],[5,0],[0,2],[6,2],[7,5],[7,1],[7,6],[7,7]]
    pl=[ch1,ch2]
    if pl in l:
        if (pts[6][1]<pts[8][1] and pts[10][1]<pts[12][1] and pts[14][1]<pts[16][1] and pts[18][1]>pts[20][1]):
            ch1=1

    l=[[1,5],[1,7],[1,1],[1,6],[1,3],[1,0]]
    pl=[ch1,ch2]
    if pl in l:
        if (pts[4][0]<pts[5][0]+15) and (pts[6][1]<pts[8][1] and pts[10][1]<pts[12][1] and pts[14][1]<pts[16][1] and pts[18][1]>pts[20][1]):
            ch1=7

    l=[[5,5],[5,0],[5,4],[5,1],[4,6],[4,1],[7,6],[3,0],[3,5]]
    pl=[ch1,ch2]
    if pl in l:
        if (pts[6][1]>pts[8][1] and pts[10][1]>pts[12][1] and pts[14][1]<pts[16][1] and pts[18][1]<pts[20][1]) and pts[4][1]>pts[14][1]:
            ch1=1

    fg=13
    l=[[3,5],[3,0],[3,6],[5,1],[4,1],[2,0],[5,0],[5,5]]
    pl=[ch1,ch2]
    if pl in l:
        if not (pts[0][0]+fg<pts[8][0] and pts[0][0]+fg<pts[12][0] and pts[0][0]+fg<pts[16][0] and pts[0][0]+fg<pts[20][0]) and \
                not (pts[0][0]>pts[8][0] and pts[0][0]>pts[12][0] and pts[0][0]>pts[16][0] and pts[0][0]>pts[20][0]) and \
                distance(pts[4],pts[11])<50:
            ch1=1

    l=[[5,0],[5,5],[0,1]]
    pl=[ch1,ch2]
    if pl in l:
        if pts[6][1]>pts[8][1] and pts[10][1]>pts[12][1] and pts[14][1]>pts[16][1]:
            ch1=1

    # ── Subgroup classification ───────────────────────────────────────────
    if ch1==0:
        ch1='S'
        if pts[4][0]<pts[6][0] and pts[4][0]<pts[10][0] and pts[4][0]<pts[14][0] and pts[4][0]<pts[18][0]: ch1='A'
        if pts[4][0]>pts[6][0] and pts[4][0]<pts[10][0] and pts[4][0]<pts[14][0] and pts[4][0]<pts[18][0] and pts[4][1]<pts[14][1] and pts[4][1]<pts[18][1]: ch1='T'
        if pts[4][1]>pts[8][1] and pts[4][1]>pts[12][1] and pts[4][1]>pts[16][1] and pts[4][1]>pts[20][1]: ch1='E'
        if pts[4][0]>pts[6][0] and pts[4][0]>pts[10][0] and pts[4][0]>pts[14][0] and pts[4][1]<pts[18][1]: ch1='M'
        if pts[4][0]>pts[6][0] and pts[4][0]>pts[10][0] and pts[4][1]<pts[18][1] and pts[4][1]<pts[14][1]: ch1='N'

    if ch1==2:
        ch1='C' if distance(pts[12],pts[4])>42 else 'O'

    if ch1==3:
        ch1='G' if distance(pts[8],pts[12])>72 else 'H'

    if ch1==7:
        ch1='Y' if distance(pts[8],pts[4])>42 else 'J'

    if ch1==4: ch1='L'
    if ch1==6: ch1='X'

    if ch1==5:
        if pts[4][0]>pts[12][0] and pts[4][0]>pts[16][0] and pts[4][0]>pts[20][0]:
            ch1='Z' if pts[8][1]<pts[5][1] else 'Q'
        else:
            ch1='P'

    if ch1==1:
        if pts[6][1]>pts[8][1] and pts[10][1]>pts[12][1] and pts[14][1]>pts[16][1] and pts[18][1]>pts[20][1]: ch1='B'
        if pts[6][1]>pts[8][1] and pts[10][1]<pts[12][1] and pts[14][1]<pts[16][1] and pts[18][1]<pts[20][1]: ch1='D'
        if pts[6][1]<pts[8][1] and pts[10][1]>pts[12][1] and pts[14][1]>pts[16][1] and pts[18][1]>pts[20][1]: ch1='F'
        if pts[6][1]<pts[8][1] and pts[10][1]<pts[12][1] and pts[14][1]<pts[16][1] and pts[18][1]>pts[20][1]: ch1='I'
        if pts[6][1]>pts[8][1] and pts[10][1]>pts[12][1] and pts[14][1]>pts[16][1] and pts[18][1]<pts[20][1]: ch1='W'
        if pts[6][1]>pts[8][1] and pts[10][1]>pts[12][1] and pts[14][1]<pts[16][1] and pts[18][1]<pts[20][1] and pts[4][1]<pts[9][1]: ch1='K'
        if ((distance(pts[8],pts[12])-distance(pts[6],pts[10]))<8) and (pts[6][1]>pts[8][1] and pts[10][1]>pts[12][1] and pts[14][1]<pts[16][1] and pts[18][1]<pts[20][1]): ch1='U'
        if ((distance(pts[8],pts[12])-distance(pts[6],pts[10]))>=8) and (pts[6][1]>pts[8][1] and pts[10][1]>pts[12][1] and pts[14][1]<pts[16][1] and pts[18][1]<pts[20][1]) and pts[4][1]>pts[9][1]: ch1='V'
        if pts[8][0]>pts[12][0] and (pts[6][1]>pts[8][1] and pts[10][1]>pts[12][1] and pts[14][1]<pts[16][1] and pts[18][1]<pts[20][1]): ch1='R'

    if ch1==1 or ch1 in ('E','S','X','Y','B'):
        if pts[6][1]>pts[8][1] and pts[10][1]<pts[12][1] and pts[14][1]<pts[16][1] and pts[18][1]>pts[20][1]: ch1=" "

    if ch1 in ('E','Y','B'):
        if (pts[4][0]<pts[5][0]) and (pts[6][1]>pts[8][1] and pts[10][1]>pts[12][1] and pts[14][1]>pts[16][1] and pts[18][1]>pts[20][1]):
            ch1="next"

    if ch1 in ('Next','B','C','H','F','X'):
        if (pts[0][0]>pts[8][0] and pts[0][0]>pts[12][0] and pts[0][0]>pts[16][0] and pts[0][0]>pts[20][0]) and \
                (pts[4][1]<pts[8][1] and pts[4][1]<pts[12][1] and pts[4][1]<pts[16][1] and pts[4][1]<pts[20][1]) and \
                (pts[4][1]<pts[6][1] and pts[4][1]<pts[10][1] and pts[4][1]<pts[14][1] and pts[4][1]<pts[18][1]):
            ch1='Backspace'

    return ch1


def process_frame(frame_bgr, state: SignState):
    """
    Process one BGR frame. Updates state in-place.
    Returns (annotated_rgb_frame, skeleton_frame_rgb).
    skeleton_frame_rgb is None if no hand detected.
    """
    _load_resources()

    cv2image = cv2.flip(frame_bgr, 1)
    cv2image_copy = np.array(cv2image)
    cv2image_rgb = cv2.cvtColor(cv2image, cv2.COLOR_BGR2RGB)

    skeleton_out = None

    hands = _hd.findHands(cv2image, draw=False, flipType=True)
    if hands and hands[0]:
        hand = hands[0]
        handmap = hand[0]
        x, y, w, h = handmap['bbox']

        y1 = max(0, y - offset)
        y2 = y + h + offset
        x1 = max(0, x - offset)
        x2 = x + w + offset
        image = cv2image_copy[y1:y2, x1:x2]

        white = np.ones((400, 400, 3), dtype=np.uint8) * 255

        if image.size > 0:
            handz = _hd2.findHands(image, draw=False, flipType=True)
            if handz and handz[0]:
                hand2 = handz[0]
                handmap2 = hand2[0]
                state.pts = handmap2['lmList']

                os_x = ((400 - w) // 2) - 15
                os_y = ((400 - h) // 2) - 15

                connections = [
                    list(range(0, 4)), list(range(5, 8)), list(range(9, 12)),
                    list(range(13, 16)), list(range(17, 20))
                ]
                for seg in connections:
                    for t in seg:
                        cv2.line(white,
                                 (state.pts[t][0]+os_x, state.pts[t][1]+os_y),
                                 (state.pts[t+1][0]+os_x, state.pts[t+1][1]+os_y),
                                 (0, 220, 120), 3)

                for a, b in [(5,9),(9,13),(13,17),(0,5),(0,17)]:
                    cv2.line(white,
                             (state.pts[a][0]+os_x, state.pts[a][1]+os_y),
                             (state.pts[b][0]+os_x, state.pts[b][1]+os_y),
                             (0, 220, 120), 3)

                for i in range(21):
                    cv2.circle(white, (state.pts[i][0]+os_x, state.pts[i][1]+os_y), 4, (0, 80, 255), -1)

                ch1 = predict(white, state.pts, _model)
                _update_state(state, ch1)

                skeleton_out = white   # already RGB-safe (drawn on white)

    return cv2image_rgb, skeleton_out


def _update_state(state: SignState, ch1):
    """Mirror the original string/word/suggestion update logic."""
    ddd = _ddd

    if ch1 == "next" and state.prev_char != "next":
        prev2 = state.ten_prev_char[(state.count - 2) % 10]
        if prev2 != "next":
            if prev2 == "Backspace":
                state.str = state.str[:-1]
            else:
                state.str += prev2
        else:
            prev0 = state.ten_prev_char[state.count % 10]
            if prev0 != "Backspace":
                state.str += prev0

    if ch1 == "  " and state.prev_char != "  ":
        state.str += "  "

    state.prev_char = ch1
    state.current_symbol = ch1
    state.count += 1
    state.ten_prev_char[state.count % 10] = ch1

    # Suggestions
    if len(state.str.strip()) != 0:
        st_idx = state.str.rfind(" ")
        word = state.str[st_idx + 1:]
        state.word = word
        if len(word.strip()) != 0:
            ddd.check(word)
            suggestions = ddd.suggest(word)
            state.word1 = suggestions[0] if len(suggestions) >= 1 else " "
            state.word2 = suggestions[1] if len(suggestions) >= 2 else " "
            state.word3 = suggestions[2] if len(suggestions) >= 3 else " "
            state.word4 = suggestions[3] if len(suggestions) >= 4 else " "
        else:
            state.word1 = state.word2 = state.word3 = state.word4 = " "