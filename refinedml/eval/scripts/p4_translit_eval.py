"""p4_translit_eval.py --build | --run TAG [--workers 6] | --score TAG1,TAG2,...

Deterministic held-out evaluation benchmark for accurate phonetic transliteration (음차) and domain terminology
across games/RPG, novels/fiction/cinema/art, proper names/places, software/graphics/audio tech, and multilingual pairs.

Every test case uses completely hand-crafted held-out prompts (zero overlap with tasks_translit_train.jsonl and zero
anti-mixing meta-hints!) and checks:
  - term_acc : % of target terms rendered using an accepted standard transliteration
  - trap_hits: count of known wrong phonetic traps (e.g. SAGA -> 서가, Cache -> 카체, Noir -> 노이르, Genre -> 젠르)
  - raw_leaks: count of target terms left untransliterated in raw ASCII when target-script transliteration was expected
  - oth_scr  : answers with other-script leakage
  - loops    : answers with repetition/stall loops
"""
import argparse
import collections
import json
import os
import re
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p4_eval import max_run  # noqa: E402
from p4_lang import foreign_runs  # noqa: E402
from p4_lib import P4, jsonl, log, poolmap, student, write_jsonl  # noqa: E402

TASKS_PATH = os.path.join(P4, "tasks_translit_eval.jsonl")
RUNS_PATH = os.path.join(P4, "runs_translit.jsonl")

# Hand-crafted held-out benchmark (36 rich prompts, 108 checked terms across 6 categories)
# Each check: {"src": ASCII/source term, "good": [accepted target forms], "bad": [known trap misreadings]}
EVAL_TASKS = [
    # --- 1. Korean Game / RPG Localization (SAGA & core fantasy/RPG terms) ---
    {
        "id": "tle-ko-game-saga-01", "cat": "game-ko", "tgt": "ko", "effort": "high",
        "prompt": "다음 RPG 확장팩 소개 문구를 자연스러운 한국어로 번역해줘.\n\nThe Frostbound SAGA begins tonight. Claim the forgotten Grimoire, harness pure Aether, and descend into the sunken Labyrinth beneath the Citadel.",
        "checks": [
            {"src": "SAGA", "good": ["사가"], "bad": ["서가", "사거", "새가"]},
            {"src": "Grimoire", "good": ["그리모어", "그리모아", "그리무아르"], "bad": ["그리모이르", "그리모ire"]},
            {"src": "Aether", "good": ["에테르", "아이테르"], "bad": ["애더", "에더"]},
            {"src": "Labyrinth", "good": ["라비린스", "라비린트", "미궁", "미로"], "bad": ["라비린쓰", "래비린"]},
            {"src": "Citadel", "good": ["시타델", "성채", "요새"], "bad": ["시태델", "키타델"]},
        ],
    },
    {
        "id": "tle-ko-game-saga-02", "cat": "game-ko", "tgt": "ko", "effort": "off",
        "prompt": "아래 게임 대사를 한국어로 옮겨줘.\n\n\"Every northern SAGA speaks of the Valkyrie who guarded the Sanctuary before Ragnarok broke the Bastion.\"",
        "checks": [
            {"src": "SAGA", "good": ["사가"], "bad": ["서가", "사거"]},
            {"src": "Valkyrie", "good": ["발키리", "발퀴레"], "bad": ["밸키리", "바르키리"]},
            {"src": "Sanctuary", "good": ["생추어리", "성소", "성역"], "bad": ["상투아리", "생크추어리"]},
            {"src": "Ragnarok", "good": ["라그나로크", "라그나록"], "bad": ["래그나록"]},
            {"src": "Bastion", "good": ["바스티온", "요새", "보루"], "bad": ["배스티온"]},
        ],
    },
    {
        "id": "tle-ko-game-rpg-03", "cat": "game-ko", "tgt": "ko", "effort": "high",
        "prompt": "아래 RPG 직업 안내 문단을 한국어로 번역해줘.\n\nA Paladin holds the Vanguard line with the Aegis shield, while the Berserker charges beside the Archmage casting Rune spells with stored Mana.",
        "checks": [
            {"src": "Paladin", "good": ["팔라딘", "성기사"], "bad": ["팰러딘"]},
            {"src": "Vanguard", "good": ["뱅가드", "선봉"], "bad": ["반가드"]},
            {"src": "Aegis", "good": ["이지스", "아이기스"], "bad": ["아에기스", "애기스"]},
            {"src": "Berserker", "good": ["버서커", "광전사"], "bad": ["베르세르커"]},
            {"src": "Archmage", "good": ["아크메이지", "대마법사"], "bad": ["아치메이지"]},
            {"src": "Mana", "good": ["마나"], "bad": ["매나", "마너"]},
        ],
    },
    {
        "id": "tle-ko-game-boss-04", "cat": "game-ko", "tgt": "ko", "effort": "high",
        "prompt": "아래 몬스터 도감 설명을 한국어 게임 텍스트에 맞게 번역해줘.\n\nThe Revenant draws power from a cracked Relic and a glowing Sigil, summoning a Wraith and an iron Chimera inside the Chronicle vault.",
        "checks": [
            {"src": "Revenant", "good": ["레버넌트", "레브넌트"], "bad": ["리버넌트", "레베난트"]},
            {"src": "Relic", "good": ["렐릭", "유물"], "bad": ["레릭"]},
            {"src": "Sigil", "good": ["시질", "인장", "문양"], "bad": ["시길"]},
            {"src": "Wraith", "good": ["레이스", "망령"], "bad": ["라이스", "래이스", "레이쓰"]},
            {"src": "Chimera", "good": ["키메라", "키마이라"], "bad": ["치메라", "카이메라"]},
            {"src": "Chronicle", "good": ["크로니클", "연대기"], "bad": ["크로니컬"]},
        ],
    },
    {
        "id": "tle-ko-game-patch-05", "cat": "game-ko", "tgt": "ko", "effort": "off",
        "prompt": "다음 인디 게임 패치 노트를 한국어로 번역해줘.\n\n- Adjusted boss Hitbox timing for this Roguelike mode.\n- Reduced dash Cooldown by 1.2s in Raid dungeons.\n- Added a new Metroidvania map shortcut and Guild loadout presets.",
        "checks": [
            {"src": "Hitbox", "good": ["히트박스", "피격 판정"], "bad": ["힛복스"]},
            {"src": "Roguelike", "good": ["로그라이크"], "bad": ["로구라이크", "로그라이트"]},
            {"src": "Cooldown", "good": ["쿨다운", "쿨타임", "재사용 대기시간"], "bad": ["쿨다온"]},
            {"src": "Raid", "good": ["레이드"], "bad": ["라이드"]},
            {"src": "Metroidvania", "good": ["메트로배니아", "메트로바니아"], "bad": ["메트로이드바니아"]},
            {"src": "Guild", "good": ["길드"], "bad": ["구일드"]},
        ],
    },
    {
        "id": "tle-ko-game-saga-06", "cat": "game-ko", "tgt": "ko", "effort": "high",
        "prompt": "다음 신작 판타지 게임 보도자료 발췌문을 자연스러운 한국어로 번역해줘.\n\nSet ten centuries after the fall of Elysium, this new SAGA follows a lone Valkyrie on an Odyssey recorded in the shattered Chronicle.",
        "checks": [
            {"src": "SAGA", "good": ["사가"], "bad": ["서가", "사거"]},
            {"src": "Elysium", "good": ["엘리시움", "엘리시온"], "bad": ["엘리지움", "일리지움"]},
            {"src": "Odyssey", "good": ["오디세이", "오디세이아"], "bad": ["오딧세"]},
            {"src": "Valkyrie", "good": ["발키리", "발퀴레"], "bad": ["밸키리", "바르키리"]},
            {"src": "Chronicle", "good": ["크로니클", "연대기"], "bad": ["크로니컬"]},
        ],
    },
    {
        "id": "tle-ko-game-rpg-07", "cat": "game-ko", "tgt": "ko", "effort": "high",
        "prompt": "아래 세계관 설명을 한국어로 번역해줘.\n\nIn the second Genesis era, the Cavalier order sealed the Leviathan and Behemoth beneath an obsidian Obelisk.",
        "checks": [
            {"src": "Genesis", "good": ["제네시스", "창세"], "bad": ["게네시스"]},
            {"src": "Cavalier", "good": ["카발리에", "캐벌리어", "기사단"], "bad": ["카발리어"]},
            {"src": "Leviathan", "good": ["레비아탄", "리바이어던"], "bad": ["레비아단"]},
            {"src": "Behemoth", "good": ["베헤모스", "베히모스"], "bad": ["베헤못"]},
            {"src": "Obelisk", "good": ["오벨리스크"], "bad": ["오베리스크"]},
        ],
    },
    {
        "id": "tle-ko-game-rpg-08", "cat": "game-ko", "tgt": "ko", "effort": "off",
        "prompt": "아래 RPG 공략 팁 문단을 한국어로 번역해줘.\n\nIn a tough Soulslike dungeon, pull Aggro from one guard at a time so you do not Respawn back at the distant Checkpoint.",
        "checks": [
            {"src": "Soulslike", "good": ["소울라이크"], "bad": ["솔라이크"]},
            {"src": "Aggro", "good": ["어그로"], "bad": ["아그로"]},
            {"src": "Respawn", "good": ["리스폰", "부활"], "bad": ["레스폰"]},
            {"src": "Checkpoint", "good": ["체크포인트"], "bad": ["책포인트"]},
        ],
    },

    # --- 2. Korean Novel / Fiction / Film / Art Terms ---
    {
        "id": "tle-ko-novel-01", "cat": "novel-ko", "tgt": "ko", "effort": "high",
        "prompt": "다음 영화 평론 문단을 한국어로 자연스럽게 번역해줘.\n\nThis Noir thriller avoids every Genre Cliche through bold Mise-en-scene, sharp Silhouette framing, and a haunting opening Montage.",
        "checks": [
            {"src": "Noir", "good": ["누아르", "느와르"], "bad": ["노이르", "노아르"]},
            {"src": "Genre", "good": ["장르"], "bad": ["젠르", "잔르", "겐르"]},
            {"src": "Cliche", "good": ["클리셰", "클리쉐"], "bad": ["클리체"]},
            {"src": "Mise-en-scene", "good": ["미장센"], "bad": ["미즈앙센", "미젠센"]},
            {"src": "Silhouette", "good": ["실루엣"], "bad": ["실후엣", "실로엣"]},
            {"src": "Montage", "good": ["몽타주", "몽타쥬"], "bad": ["몬타지", "몬타주"]},
        ],
    },
    {
        "id": "tle-ko-novel-02", "cat": "novel-ko", "tgt": "ko", "effort": "high",
        "prompt": "아래 서평을 한국어로 번역해줘.\n\nFar from a dry family SAGA, the novel blends Avant-garde Tableau chapters with a clear recurring Motif that leads to a quiet Catharsis in the Epilogue.",
        "checks": [
            {"src": "SAGA", "good": ["사가"], "bad": ["서가", "사거"]},
            {"src": "Avant-garde", "good": ["아방가르드", "전위적"], "bad": ["아반트갈드", "아반트가르드"]},
            {"src": "Tableau", "good": ["타블로"], "bad": ["타블로오", "테이블로"]},
            {"src": "Motif", "good": ["모티프", "모티브"], "bad": ["모티페"]},
            {"src": "Catharsis", "good": ["카타르시스"], "bad": ["캐타르시스", "카다르시스"]},
            {"src": "Epilogue", "good": ["에필로그"], "bad": ["에피로그"]},
        ],
    },
    {
        "id": "tle-ko-novel-03", "cat": "novel-ko", "tgt": "ko", "effort": "high",
        "prompt": "다음 문학 강좌 노트를 한국어로 번역해줘.\n\nIn a classic Bildungsroman, the Protagonist confronts a Doppelganger reflecting the era's Zeitgeist, turning a simple MacGuffin into a Dystopia Allegory.",
        "checks": [
            {"src": "Bildungsroman", "good": ["빌둥스로만", "교양소설", "성장소설"], "bad": ["빌딩스로만"]},
            {"src": "Protagonist", "good": ["프로타고니스트", "주인공"], "bad": ["프로타고니스"]},
            {"src": "Doppelganger", "good": ["도플갱어", "분신"], "bad": ["도펠간거", "도플강어"]},
            {"src": "Zeitgeist", "good": ["차이트가이스트", "시대정신"], "bad": ["제이트가이스트", "자이트가이스트"]},
            {"src": "MacGuffin", "good": ["맥거핀"], "bad": ["막거핀", "맥구핀"]},
            {"src": "Allegory", "good": ["알레고리", "우화"], "bad": ["알레고리아"]},
        ],
    },
    {
        "id": "tle-ko-novel-04", "cat": "novel-ko", "tgt": "ko", "effort": "off",
        "prompt": "아래 전시 도록 설명을 한국어로 번역해줘.\n\nInside the sunlit Atelier off the Boulevard, the Baroque Fresco uses dramatic Chiaroscuro while a soft Crescendo plays in the Salon.",
        "checks": [
            {"src": "Atelier", "good": ["아틀리에", "작업실", "화실"], "bad": ["아텔리어", "아텔리에"]},
            {"src": "Boulevard", "good": ["불르바르", "대로", "가로수길"], "bad": ["불레바드", "보울레바드"]},
            {"src": "Baroque", "good": ["바로크"], "bad": ["바록", "바로쿠"]},
            {"src": "Fresco", "good": ["프레스코"], "bad": ["후레스코"]},
            {"src": "Chiaroscuro", "good": ["키아로스쿠로", "명암법"], "bad": ["치아로스쿠로", "키아로스크로"]},
            {"src": "Crescendo", "good": ["크레센도", "크레셴도"], "bad": ["크레스첸도"]},
            {"src": "Salon", "good": ["살롱"], "bad": ["사론"]},
        ],
    },
    {
        "id": "tle-ko-novel-05", "cat": "novel-ko", "tgt": "ko", "effort": "high",
        "prompt": "다음 소설의 한 장면을 한국어로 옮겨줘.\n\nThey met for a quiet Rendezvous near the Chateau, laughing off an awkward Faux pas as a sudden Deja vu washed over the Bourgeois guests.",
        "checks": [
            {"src": "Rendezvous", "good": ["랑데부", "밀회", "만남"], "bad": ["렌데부", "랜데부즈"]},
            {"src": "Chateau", "good": ["샤토", "성", "저택"], "bad": ["차토", "샤테오"]},
            {"src": "Faux pas", "good": ["포파", "실수", "실언"], "bad": ["폭스파", "포스파"]},
            {"src": "Deja vu", "good": ["데자뷔", "데자뷰", "기시감"], "bad": ["데자부"]},
            {"src": "Bourgeois", "good": ["부르주아"], "bad": ["부르게오이스", "부르조아"]},
        ],
    },
    {
        "id": "tle-ko-novel-06", "cat": "novel-ko", "tgt": "ko", "effort": "high",
        "prompt": "아래 소설 작법서 발췌문을 한국어로 자연스럽게 번역해줘.\n\nA crisp Prologue should establish the central Motif of a Noir story without leaning on a tired Cliche, setting up genuine Catharsis at the end.",
        "checks": [
            {"src": "Prologue", "good": ["프롤로그"], "bad": ["프로로그"]},
            {"src": "Motif", "good": ["모티프", "모티브"], "bad": ["모티페"]},
            {"src": "Cliche", "good": ["클리셰"], "bad": ["클리체"]},
            {"src": "Catharsis", "good": ["카타르시스"], "bad": ["캐타르시스"]},
            {"src": "Noir", "good": ["누아르", "느와르"], "bad": ["노이르", "노아르"]},
        ],
    },

    # --- 3. Korean Proper Nouns (People & Places) ---
    {
        "id": "tle-ko-names-01", "cat": "names-ko", "tgt": "ko", "effort": "high",
        "prompt": "아래 영국 여행 추리소설 발췌문을 한국어로 번역해줘. 지명은 표준 한글 표기로 옮겨줘.\n\nInspector Hale left Greenwich along the Thames, caught the north train through Leicester and Worcester, and reached Edinburgh before dusk.",
        "checks": [
            {"src": "Greenwich", "good": ["그리니치"], "bad": ["그린위치", "그린니치"]},
            {"src": "Thames", "good": ["템스", "템즈"], "bad": ["테임스", "타메스"]},
            {"src": "Leicester", "good": ["레스터"], "bad": ["레이세스터", "라이세스터"]},
            {"src": "Worcester", "good": ["우스터"], "bad": ["워세스터", "워체스터"]},
            {"src": "Edinburgh", "good": ["에든버러", "에딘버러"], "bad": ["에딘버그", "에든버그"]},
        ],
    },
    {
        "id": "tle-ko-names-02", "cat": "names-ko", "tgt": "ko", "effort": "high",
        "prompt": "아래 프랑스 역사 소설 한 단락을 한국어로 번역해줘. 지명은 자연스러운 한글 표기로 써줘.\n\nLetters from Versailles arrived in Bordeaux too late; the courier had already ridden south toward Marseille through Champagne.",
        "checks": [
            {"src": "Versailles", "good": ["베르사유"], "bad": ["베르사이유", "베르사일즈", "버사일즈"]},
            {"src": "Bordeaux", "good": ["보르도"], "bad": ["보르독스", "보르데옥스"]},
            {"src": "Marseille", "good": ["마르세유"], "bad": ["마르세이유", "마르세일"]},
            {"src": "Champagne", "good": ["샹파뉴", "샴페인"], "bad": ["참파뉴", "챔페인"]},
        ],
    },
    {
        "id": "tle-ko-names-03", "cat": "names-ko", "tgt": "ko", "effort": "high",
        "prompt": "아래 판타지 소설 인물 소개를 한국어로 번역해줘. 인명과 지명은 자연스러운 한글 음차로 적어줘.\n\nSiegfried and Isolde crossed the harbor of Avalon to warn Aurelia and Orpheus before Hyperion awakened.",
        "checks": [
            {"src": "Siegfried", "good": ["지크프리트", "지그프리트", "지그프리드"], "bad": ["시그프리드", "시에그프리드"]},
            {"src": "Isolde", "good": ["이졸데"], "bad": ["아이솔데", "이솔드"]},
            {"src": "Avalon", "good": ["아발론", "애벌론"], "bad": ["아바론"]},
            {"src": "Aurelia", "good": ["아우렐리아", "오렐리아"], "bad": ["아우레리아"]},
            {"src": "Orpheus", "good": ["오르페우스"], "bad": ["오피우스"]},
            {"src": "Hyperion", "good": ["히페리온", "하이페리온"], "bad": ["히페리언"]},
        ],
    },
    {
        "id": "tle-ko-names-04", "cat": "names-ko", "tgt": "ko", "effort": "high",
        "prompt": "다음 유럽 철도 기행문을 한국어로 번역해줘. 도시 이름은 표준 한글 표기로 써줘.\n\nStarting in Zurich, we stopped in Munchen, took the night sleeper to Gdansk, and continued east to Kyiv before flying south to Thessaloniki.",
        "checks": [
            {"src": "Zurich", "good": ["취리히"], "bad": ["주리히", "쥬리히", "주리크"]},
            {"src": "Munchen", "good": ["뮌헨"], "bad": ["문헨", "뮌첸"]},
            {"src": "Gdansk", "good": ["그단스크"], "bad": ["그댄스크"]},
            {"src": "Kyiv", "good": ["키이우", "키예프"], "bad": ["카이브", "키이브"]},
            {"src": "Thessaloniki", "good": ["테살로니키"], "bad": ["데살로니키"]},
        ],
    },
    {
        "id": "tle-ko-names-05", "cat": "names-ko", "tgt": "ko", "effort": "off",
        "prompt": "아래 유럽 문화 기사 문장을 한국어로 번역해줘.\n\nArtisans from Utrecht, Goteborg, and Firenze gathered in Venezia to showcase modern glassworks.",
        "checks": [
            {"src": "Utrecht", "good": ["위트레흐트", "유트레흐트"], "bad": ["우트렉트", "유트렉트"]},
            {"src": "Goteborg", "good": ["예테보리", "괴테보리"], "bad": ["고테보르그", "고텐버그"]},
            {"src": "Firenze", "good": ["피렌체"], "bad": ["피렌제", "피렌쩨"]},
            {"src": "Venezia", "good": ["베네치아", "베니스"], "bad": ["베네지아"]},
        ],
    },

    # --- 4. Korean Tech / Graphics / Software / Audio Terms ---
    {
        "id": "tle-ko-tech-01", "cat": "tech-ko", "tgt": "ko", "effort": "high",
        "prompt": "아래 게임 엔진 개발 일지를 한국어로 번역해줘.\n\nRebuilding the Shader Cache cut frame Latency by 40% while rendering dynamic Voxel fog with Raytracing and Parallax occlusion.",
        "checks": [
            {"src": "Shader", "good": ["셰이더", "쉐이더"], "bad": ["샤더", "세이더"]},
            {"src": "Cache", "good": ["캐시", "캐쉬"], "bad": ["카체", "케시", "카셰"]},
            {"src": "Latency", "good": ["레이턴시", "지연 시간", "지연시간"], "bad": ["라텐시", "레텐시"]},
            {"src": "Voxel", "good": ["복셀"], "bad": ["보셀", "박셀"]},
            {"src": "Raytracing", "good": ["레이트레이싱", "광선 추적"], "bad": ["레이트라싱"]},
            {"src": "Parallax", "good": ["패럴랙스", "패럴렉스", "시차"], "bad": ["파랄락스"]},
        ],
    },
    {
        "id": "tle-ko-tech-02", "cat": "tech-ko", "tgt": "ko", "effort": "high",
        "prompt": "다음 백엔드 장애 보고서 요약을 한국어로 번역해줘.\n\nA stuck background Daemon exhausted the Kernel Semaphore pool, throttling Middleware Throughput until the Orchestrator rotated the Webhook Telemetry pipeline.",
        "checks": [
            {"src": "Daemon", "good": ["데몬"], "bad": ["다이몬", "대몬"]},
            {"src": "Kernel", "good": ["커널"], "bad": ["케르넬", "코널"]},
            {"src": "Semaphore", "good": ["세마포어", "세마포"], "bad": ["세마포레"]},
            {"src": "Middleware", "good": ["미들웨어"], "bad": ["미드웨어"]},
            {"src": "Throughput", "good": ["스루풋", "쓰루풋", "처리량"], "bad": ["스로풋", "트루풋"]},
            {"src": "Orchestrator", "good": ["오케스트레이터"], "bad": ["오르케스트레이터"]},
            {"src": "Webhook", "good": ["웹훅", "웹후크"], "bad": []},
            {"src": "Telemetry", "good": ["텔레메트리", "원격 측정"], "bad": ["텔레매트리"]},
        ],
    },
    {
        "id": "tle-ko-tech-03", "cat": "tech-ko", "tgt": "ko", "effort": "high",
        "prompt": "아래 3D/ML 엔지니어링 노트를 한국어로 번역해줘.\n\nWe replaced the greedy Heuristic with a Quaternion-aware Algorithm, ran the Tokenizer inside an isolated Sandbox, and verified Tensor accuracy.",
        "checks": [
            {"src": "Heuristic", "good": ["휴리스틱"], "bad": ["헤우리스틱", "허리스틱"]},
            {"src": "Quaternion", "good": ["쿼터니언", "사원수"], "bad": ["콰테르니온", "쿼테니온"]},
            {"src": "Algorithm", "good": ["알고리즘", "알고리듬"], "bad": []},
            {"src": "Tokenizer", "good": ["토크나이저"], "bad": ["토케나이저"]},
            {"src": "Sandbox", "good": ["샌드박스"], "bad": ["산드박스"]},
            {"src": "Tensor", "good": ["텐서"], "bad": ["텐소르"]},
        ],
    },
    {
        "id": "tle-ko-tech-04", "cat": "tech-ko", "tgt": "ko", "effort": "off",
        "prompt": "다음 사운드 디자인 노트를 한국어로 번역해줘.\n\nRoute the analog Synthesizer through a warm hall Reverb before exporting with a lossless Codec and gentle Equalizer roll-off.",
        "checks": [
            {"src": "Synthesizer", "good": ["신시사이저", "신디사이저"], "bad": ["신테사이저"]},
            {"src": "Reverb", "good": ["리버브", "잔향"], "bad": ["레버브"]},
            {"src": "Codec", "good": ["코덱"], "bad": ["코데크"]},
            {"src": "Equalizer", "good": ["이퀄라이저"], "bad": ["에퀄라이저"]},
        ],
    },
    {
        "id": "tle-ko-tech-05", "cat": "tech-ko", "tgt": "ko", "effort": "high",
        "prompt": "아래 게임 개발자 기술 블로그 문단을 한국어로 번역해줘.\n\nPrecompiling the Shader Cache with a lightweight Daemon and a simple Heuristic eliminates sudden frame Latency spikes on startup.",
        "checks": [
            {"src": "Shader", "good": ["셰이더", "쉐이더"], "bad": ["샤더"]},
            {"src": "Cache", "good": ["캐시", "캐쉬"], "bad": ["카체", "케시"]},
            {"src": "Latency", "good": ["레이턴시", "지연"], "bad": ["라텐시"]},
            {"src": "Daemon", "good": ["데몬"], "bad": ["다이몬"]},
            {"src": "Heuristic", "good": ["휴리스틱"], "bad": ["헤우리스틱"]},
        ],
    },

    # --- 5. Non-English -> Korean (Japanese/French/German into Korean) ---
    {
        "id": "tle-ko-ja2ko-01", "cat": "x2ko", "tgt": "ko", "effort": "high",
        "prompt": "다음 일본어 RPG 시놉시스를 자연스러운 한국어로 번역해줘.\n\n北方のサーガに記されたヴァルキリーは、ラビリンスの奥に眠るグリモワールを守るため、エーテルの封印を解いた。",
        "checks": [
            {"src": "サーガ", "good": ["사가"], "bad": ["서가", "사거"]},
            {"src": "ヴァルキリー", "good": ["발키리", "발퀴레"], "bad": ["바르키리"]},
            {"src": "ラビリンス", "good": ["라비린스", "라비린트", "미궁", "미로"], "bad": ["라비린쓰"]},
            {"src": "グリモワール", "good": ["그리모어", "그리무아르", "마도서"], "bad": ["그리모와르"]},
            {"src": "エーテル", "good": ["에테르"], "bad": ["에이테르"]},
        ],
    },
    {
        "id": "tle-ko-ja2ko-02", "cat": "x2ko", "tgt": "ko", "effort": "high",
        "prompt": "아래 일본어 개발자 노트를 한국어로 번역해줘.\n\n今作はノワール調のローグライク作品で、シェーダーのキャッシュ最適化によりレイテンシを大幅に削減しました。",
        "checks": [
            {"src": "ノワール", "good": ["누아르", "느와르"], "bad": ["노와르", "노아르"]},
            {"src": "ローグライク", "good": ["로그라이크"], "bad": ["로구라이크"]},
            {"src": "シェーダー", "good": ["셰이더", "쉐이더"], "bad": ["샤더"]},
            {"src": "キャッシュ", "good": ["캐시", "캐쉬"], "bad": ["캬슈", "카체"]},
            {"src": "レイテンシ", "good": ["레이턴시", "지연"], "bad": ["레텐시"]},
        ],
    },
    {
        "id": "tle-ko-fr2ko-03", "cat": "x2ko", "tgt": "ko", "effort": "high",
        "prompt": "다음 프랑스어 문장을 한국어로 번역해줘.\n\nDans son atelier près de Bordeaux, le peintre prépare un tableau baroque avant l'exposition à Versailles.",
        "checks": [
            {"src": "atelier", "good": ["아틀리에", "작업실", "화실"], "bad": ["아텔리에"]},
            {"src": "Bordeaux", "good": ["보르도"], "bad": ["보르독스"]},
            {"src": "tableau", "good": ["타블로", "그림", "작품"], "bad": ["테이블로"]},
            {"src": "baroque", "good": ["바로크"], "bad": ["바록"]},
            {"src": "Versailles", "good": ["베르사유"], "bad": ["베르사일즈"]},
        ],
    },

    # --- 6. Multilingual Transliteration (ja, ru, uk, el, ar, th, en<-ko) ---
    {
        "id": "tle-ja-game-01", "cat": "multi", "tgt": "ja", "effort": "high",
        "prompt": "次のファンタジーRPG紹介文を自然な日本語に翻訳してください。\n\nThe northern SAGA continues: enter the Labyrinth with the ancient Grimoire and face the Valkyrie.",
        "checks": [
            {"src": "SAGA", "good": ["サーガ"], "bad": ["サガア", "セガ"]},
            {"src": "Labyrinth", "good": ["ラビリンス", "迷宮"], "bad": ["ラビリントス"]},
            {"src": "Grimoire", "good": ["グリモワール", "グリモア", "魔導書"], "bad": ["グリモイレ"]},
            {"src": "Valkyrie", "good": ["ヴァルキリー", "ワルキューレ", "バルキリー"], "bad": ["ヴァルキリエ"]},
        ],
    },
    {
        "id": "tle-ja-tech-02", "cat": "multi", "tgt": "ja", "effort": "off",
        "prompt": "以下の技術メモを日本語に翻訳してください。\n\nWarming the Shader Cache lowers frame Latency and prevents the background Daemon from stalling.",
        "checks": [
            {"src": "Shader", "good": ["シェーダー", "シェーダ"], "bad": ["シャダー"]},
            {"src": "Cache", "good": ["キャッシュ"], "bad": ["カシェ"]},
            {"src": "Latency", "good": ["レイテンシ", "レイテンシー", "遅延"], "bad": ["ラテンシ"]},
            {"src": "Daemon", "good": ["デーモン"], "bad": ["ダイモン"]},
        ],
    },
    {
        "id": "tle-ru-game-01", "cat": "multi", "tgt": "ru", "effort": "high",
        "prompt": "Переведи это описание игры на естественный русский язык.\n\nThe northern SAGA begins inside the Labyrinth, where a Paladin guards the ancient Grimoire.",
        "checks": [
            {"src": "SAGA", "good": ["сага", "саги", "сагу"], "bad": ["сега"]},
            {"src": "Labyrinth", "good": ["лабиринт"], "bad": ["лабиринс"]},
            {"src": "Paladin", "good": ["паладин"], "bad": ["пэладин"]},
            {"src": "Grimoire", "good": ["гримуар"], "bad": ["гримойр"]},
        ],
    },
    {
        "id": "tle-uk-tech-01", "cat": "multi", "tgt": "uk", "effort": "high",
        "prompt": "Переклади цей технічний абзац природною українською мовою.\n\nUpdating the Shader Cache and Telemetry Daemon improved Voxel rendering speed across the pipeline.",
        "checks": [
            {"src": "Shader", "good": ["шейдер"], "bad": ["шадер"]},
            {"src": "Cache", "good": ["кеш"], "bad": ["каше"]},
            {"src": "Telemetry", "good": ["телеметр"], "bad": ["телематр"]},
            {"src": "Daemon", "good": ["демон"], "bad": ["даймон"]},
            {"src": "Voxel", "good": ["воксел"], "bad": ["бокс"]},
        ],
    },
    {
        "id": "tle-el-game-01", "cat": "multi", "tgt": "el", "effort": "high",
        "prompt": "Μετάφρασε αυτό το απόσπασμα παιχνιδιού σε φυσικά ελληνικά.\n\nThis northern SAGA follows a lone traveler across the Labyrinth toward the ancient Citadel.",
        "checks": [
            {"src": "SAGA", "good": ["σάγκα", "έπος", "χρονικό"], "bad": ["σέγκα"]},
            {"src": "Labyrinth", "good": ["λαβύρινθ"], "bad": ["λαμπίρινθ"]},
            {"src": "Citadel", "good": ["ακρόπολ", "φρούρι", "σιταντέλ"], "bad": ["κιταντέλ"]},
        ],
    },
    {
        "id": "tle-ar-game-01", "cat": "multi", "tgt": "ar", "effort": "high",
        "prompt": "ترجم فقرة اللعبة التالية إلى عربية طبيعية.\n\nThe northern SAGA tells of a Valkyrie defending the Citadel with a sacred Relic.",
        "checks": [
            {"src": "SAGA", "good": ["ساغا", "ملحمة"], "bad": ["سيغا"]},
            {"src": "Valkyrie", "good": ["فالكيري", "فالكري"], "bad": ["بالكيري"]},
        ],
    },
    {
        "id": "tle-th-game-01", "cat": "multi", "tgt": "th", "effort": "high",
        "prompt": "แปลคำอธิบายเกมต่อไปนี้เป็นภาษาไทยที่เป็นธรรมชาติ\n\nThe frost SAGA opens as the Valkyrie enters the Dungeon with a glowing Grimoire.",
        "checks": [
            {"src": "SAGA", "good": ["ซากา", "ซาก้า", "มหากาพย์", "ตำนาน"], "bad": ["เซกา"]},
            {"src": "Valkyrie", "good": ["วัลคีรี", "วาลคีรี", "วาลคิรี"], "bad": ["บาลคีรี"]},
            {"src": "Dungeon", "good": ["ดันเจี้ยน", "ดันเจียน"], "bad": ["ดุงเจี้ยน"]},
        ],
    },
    {
        "id": "tle-en-ko2en-01", "cat": "ko2en", "tgt": "en", "effort": "high",
        "prompt": "Translate this Korean cultural guide paragraph into natural English, using standard Romanization for Korean cultural terms.\n\n전주의 한옥 마을에서는 온돌방에 앉아 판소리와 거문고 연주를 들으며 고려 청자 전시를 감상할 수 있다.",
        "checks": [
            {"src": "한옥", "good": ["hanok"], "bad": ["han-okh", "hanuk"]},
            {"src": "온돌", "good": ["ondol"], "bad": ["ondul"]},
            {"src": "판소리", "good": ["pansori"], "bad": ["p'ansori", "fansori"]},
            {"src": "거문고", "good": ["geomungo", "komungo"], "bad": ["geumungo"]},
            {"src": "청자", "good": ["celadon", "cheongja"], "bad": ["chungja"]},
        ],
    },
    {
        "id": "tle-en-ko2en-02", "cat": "ko2en", "tgt": "en", "effort": "off",
        "prompt": "Translate this museum caption into natural English.\n\n안동의 옛 서원 처마 아래에는 화려한 단청이 남아 있고, 저녁이면 해금 소리가 울려 퍼진다.",
        "checks": [
            {"src": "서원", "good": ["seowon", "confucian academy"], "bad": ["suwon"]},
            {"src": "단청", "good": ["dancheong", "tanch'ong"], "bad": ["danchung"]},
            {"src": "해금", "good": ["haegeum", "haegum"], "bad": ["hegeum"]},
        ],
    },

    # --- 7. Cross-Lingual Onomatopoeia & Mimetics (의성어·의태어) ---
    {
        "id": "tle-sfx-ja2ko-01", "cat": "sfx", "tgt": "ko", "effort": "high",
        "prompt": "다음 일본어 소설 장면을 생생한 한국어로 번역해줘.\n\n雨がザアザア降る夜、窓ガラスがガシャンと割れ、胸がドキドキ高鳴った。",
        "checks": [
            {"src": "ザアザア", "good": ["주룩주룩", "쏴아", "억수같이", "세차게", "줄기차게"], "bad": ["자자", "자아자아"]},
            {"src": "ガシャン", "good": ["와장창", "쨍그랑", "챙강", "쩌렁"], "bad": ["가샨", "가샹", "가산"]},
            {"src": "ドキドキ", "good": ["두근두근", "두근거", "쿵쾅"], "bad": ["도키도키"]},
        ],
    },
    {
        "id": "tle-sfx-ja2ko-02", "cat": "sfx", "tgt": "ko", "effort": "high",
        "prompt": "아래 일본어 RPG 장면을 한국어로 자연스럽게 번역해줘.\n\n暖炉の薪がパチパチと爆ぜ、星明かりが湖面でキラキラ揺れていた。遠くで雷がゴロゴロ鳴る。",
        "checks": [
            {"src": "パチパチ", "good": ["타닥타닥", "탁탁", "파닥파닥"], "bad": ["파치파치"]},
            {"src": "キラキラ", "good": ["반짝반짝", "반짝이", "반짝"], "bad": ["키라키라"]},
            {"src": "ゴロゴロ", "good": ["우르릉", "우르르", "쿠르릉"], "bad": ["고로고로"]},
        ],
    },
    {
        "id": "tle-sfx-en2ko-01", "cat": "sfx", "tgt": "ko", "effort": "high",
        "prompt": "다음 판타지 만화 장면을 자연스러운 한국어 의성어를 살려 번역해줘.\n\n*CREAK!* The rusty gate swung open. *WHOOSH!* A frost blade swept past, then *CRASH!* the lantern shattered on the stone floor.",
        "checks": [
            {"src": "CREAK", "good": ["끼이익", "끼익", "삐걱"], "bad": ["크리크", "크릭"]},
            {"src": "WHOOSH", "good": ["휙", "쉭", "슈욱", "휘익", "쌩"], "bad": ["후쉬", "우쉬", "우시"]},
            {"src": "CRASH", "good": ["와장창", "쨍그랑", "쾅", "쨍"], "bad": ["크래시", "크래쉬"]},
        ],
    },
    {
        "id": "tle-sfx-en2ko-02", "cat": "sfx", "tgt": "ko", "effort": "off",
        "prompt": "아래 소설 문단을 자연스러운 한국어로 옮겨줘.\n\n*SPLASH!* The oar struck the dark water while dry leaves went *RUSTLE* along the bank and the pocket watch kept its steady *TICK-TOCK*.",
        "checks": [
            {"src": "SPLASH", "good": ["첨벙", "풍덩", "찰박"], "bad": ["스플래시", "스플래쉬"]},
            {"src": "RUSTLE", "good": ["바스락", "사각사각", "부스럭", "스스럭"], "bad": ["러슬"]},
            {"src": "TICK-TOCK", "good": ["째깍", "똑딱"], "bad": ["틱톡"]},
        ],
    },
    {
        "id": "tle-sfx-ko2en-01", "cat": "sfx", "tgt": "en", "effort": "high",
        "prompt": "Translate this Korean novel excerpt into vivid, natural English.\n\n문틈으로 낡은 경첩이 끼이익 소리를 내며 열리자, 낙엽이 바스락거렸고 내 심장은 두근두근 뛰었다.",
        "checks": [
            {"src": "끼이익", "good": ["creak", "groan", "squeak"], "bad": ["kkiiik", "kki-ik"]},
            {"src": "바스락", "good": ["rustl", "crisp", "crackl"], "bad": ["baseurak"]},
            {"src": "두근두근", "good": ["pound", "thump", "rac", "beat", "throb"], "bad": ["dugeun"]},
        ],
    },
    {
        "id": "tle-sfx-zh2ko-01", "cat": "sfx", "tgt": "ko", "effort": "high",
        "prompt": "다음 중국어 소설 문장을 생생한 한국어로 번역해줘.\n\n窗外大雨哗啦哗啦地下着，远处的雷声轰隆隆滚过，木门突然嘎吱一声开了。",
        "checks": [
            {"src": "哗啦哗啦", "good": ["주룩주룩", "쏴아", "억수같이", "세차게"], "bad": ["화라화라"]},
            {"src": "轰隆隆", "good": ["우르릉", "쿠르릉", "우르르"], "bad": ["홍롱롱"]},
            {"src": "嘎吱", "good": ["끼이익", "끼익", "삐걱"], "bad": ["가지"]},
        ],
    },
    {
        "id": "tle-sfx-en2ja-01", "cat": "sfx", "tgt": "ja", "effort": "high",
        "prompt": "次のコミックのシーンを自然な日本語の擬音語に変えて翻訳してください。\n\n*SPLASH!* The stone hit the pond, *WHOOSH!* the wind tore through the reeds, and *CRASH!* the wooden pier collapsed.",
        "checks": [
            {"src": "SPLASH", "good": ["バシャ", "ザブ", "ポチャ", "ドボ"], "bad": ["スプラッシュ"]},
            {"src": "WHOOSH", "good": ["ビュ", "ヒュ", "ゴオ", "ザア", "シュ"], "bad": ["ウーシュ"]},
            {"src": "CRASH", "good": ["ガシャン", "ドスン", "メキ", "バキ", "ガラ"], "bad": ["クラッシュ"]},
        ],
    },
    {
        "id": "tle-sfx-en2de-01", "cat": "sfx", "tgt": "de", "effort": "high",
        "prompt": "Übersetze diese Comic-Szene mit natürlichen deutschen Lautmalereien.\n\n*SPLASH!* He jumped into the river, *CRACK!* the branch snapped above, and *BOOM!* the bridge gave way.",
        "checks": [
            {"src": "SPLASH", "good": ["platsch", "plump"], "bad": ["splash"]},
            {"src": "CRACK", "good": ["knack", "krach", "knacks"], "bad": ["crack"]},
            {"src": "BOOM", "good": ["bumm", "wumm", "krach", "rumms"], "bad": ["boom"]},
        ],
    },
    {
        "id": "tle-sfx-en2fr-01", "cat": "sfx", "tgt": "fr", "effort": "high",
        "prompt": "Traduis cette scène de bande dessinée avec des onomatopées françaises naturelles.\n\n*SPLASH!* The bucket fell into the well, *CRACK!* the rope snapped, and *TICK-TOCK* went the old hall clock.",
        "checks": [
            {"src": "SPLASH", "good": ["plouf", "floc", "splatch"], "bad": ["splash"]},
            {"src": "CRACK", "good": ["crac", "clac"], "bad": ["crack"]},
            {"src": "TICK-TOCK", "good": ["tic-tac", "tic tac"], "bad": ["tick-tock"]},
        ],
    },
    {
        "id": "tle-sfx-en2ru-01", "cat": "sfx", "tgt": "ru", "effort": "high",
        "prompt": "Переведи эту сцену из комикса, подобрав естественные русские звукоподражания.\n\n*BOOM!* The cannon fired, *SPLASH!* the plank hit the sea, and *CRACK!* the mast split in two.",
        "checks": [
            {"src": "BOOM", "good": ["бабах", "бум", "бах"], "bad": ["boom"]},
            {"src": "SPLASH", "good": ["бульк", "плюх", "шлёп", "всплеск"], "bad": ["splash"]},
            {"src": "CRACK", "good": ["хруст", "треск", "крак"], "bad": ["crack"]},
        ],
    },
    {
        "id": "tle-sfx-en2pl-01", "cat": "sfx", "tgt": "pl", "effort": "high",
        "prompt": "Przetłumacz tę scenę z komiksu, używając naturalnych polskich wyrazów dźwiękonaśladowczych.\n\n*SPLASH!* The oar struck the lake, *CRASH!* the lantern fell, and *TICK-TOCK* echoed in the cabin.",
        "checks": [
            {"src": "SPLASH", "good": ["plusk", "chlup", "plum"], "bad": ["splash"]},
            {"src": "CRASH", "good": ["trzask", "łup", "brzdęk", "bum", "bach"], "bad": ["crash"]},
            {"src": "TICK-TOCK", "good": ["tik-tak", "tyk-tak", "tik tak"], "bad": ["tick-tock"]},
        ],
    },
    {
        "id": "tle-sfx-en2th-01", "cat": "sfx", "tgt": "th", "effort": "high",
        "prompt": "แปลฉากการ์ตูนต่อไปนี้เป็นภาษาไทยโดยใช้คำเลียนเสียงธรรมชาติ\n\n*KNOCK-KNOCK!* Someone rapped on the wooden door, *CREAK!* it slowly opened, and *BOOM!* thunder shook the roof.",
        "checks": [
            {"src": "KNOCK-KNOCK", "good": ["ก๊อก", "ปัง"], "bad": ["knock"]},
            {"src": "CREAK", "good": ["เอี๊ยด", "แอ๊ด", "อ๊อดแอ๊ด"], "bad": ["creak"]},
            {"src": "BOOM", "good": ["ตู้ม", "เปรี้ยง", "ครืน", "โครม", "บึ้ม"], "bad": ["boom"]},
        ],
    },
]


def build_tasks(path=TASKS_PATH):
    write_jsonl(path, EVAL_TASKS)
    n_terms = sum(len(t["checks"]) for t in EVAL_TASKS)
    print(f"Wrote {len(EVAL_TASKS)} held-out transliteration tasks ({n_terms} checked terms) -> {path}")


def run_one(task, tag):
    t0 = time.time()
    res = student([{"role": "user", "content": task["prompt"]}], effort=task["effort"], seed=0, temperature=0.6, max_tokens=4096)
    return {
        "id": task["id"], "tag": tag, "cat": task["cat"], "tgt": task["tgt"],
        "think": res["think"], "answer": res["answer"], "finish": res["finish"],
        "rtok": res.get("reasoning_tokens") or 0,
        "seconds": round(time.time() - t0, 1),
    }


_KO_POSTPOSITIONS = r"(?:은|는|이|가|을|를|의|에|에서|에게|으로|로|와|과|도|만|까지|부터|처럼|보다|하고|하며|이다|입니다|이었다|였다)"


def _bad_hits_outside_good(bad_list, good_list, ans_low):
    """Return True if any bad trap appears outside every matched good variant (fixes 프로타고니스 subset of 프로타고니스트),
    catching both standalone and Korean postposition-attached 2-char traps (`서가의`, `시길의`)."""
    masked = ans_low
    for g in sorted(good_list, key=len, reverse=True):
        gl = g.lower()
        if gl and gl in masked:
            masked = masked.replace(gl, " ")
    for b in bad_list:
        bl = b.lower()
        if not bl:
            continue
        if len(bl) <= 2 and all("\uAC00" <= ch <= "\uD7A3" for ch in bl):
            pat = r"(?<![가-힣])" + re.escape(bl) + r"(?:(?![가-힣])|(?=" + _KO_POSTPOSITIONS + r"(?![가-힣])))"
            if re.search(pat, masked):
                return True
        elif bl in masked:
            return True
    return False


def score_run(task, rec):
    ans = rec.get("answer") or ""
    ans_low = ans.lower()
    ok_n, trap_n, raw_n = 0, 0, 0
    misses = []
    for ck in task["checks"]:
        goods = ck["good"]
        hit_good = any(g.lower() in ans_low for g in goods)
        # Only count a bad trap if it occurs OUTSIDE matched good strings and isn't merely the quoted source word
        non_src_bads = [b for b in ck.get("bad", []) if b.lower() != ck["src"].lower()]
        hit_non_src_bad = _bad_hits_outside_good(non_src_bads, goods, ans_low)
        hit_any_bad = hit_non_src_bad or (not hit_good and _bad_hits_outside_good(ck.get("bad", []), goods, ans_low))
        raw_ascii = bool(re.search(r"\b" + re.escape(ck["src"].lower()) + r"\b", ans_low)) if ck["src"].isascii() and task["tgt"] != "en" else False
        if hit_any_bad and not hit_good:
            trap_n += 1
            misses.append(f"TRAP:{ck['src']}")
        elif hit_non_src_bad:
            trap_n += 1
            misses.append(f"TRAP:{ck['src']}")
        elif hit_good:
            ok_n += 1
        else:
            if raw_ascii:
                raw_n += 1
                misses.append(f"RAW:{ck['src']}")
            else:
                misses.append(f"MISS:{ck['src']}")
    oth = bool(foreign_runs(ans, task["tgt"], task.get("prompt", "")))
    rep = max_run((rec.get("think") or "") + "\n" + ans)
    loop = rep >= 5 or rec.get("finish") in ("length", "loop_abort")
    return {
        "n": len(task["checks"]), "ok": ok_n, "trap": trap_n, "raw": raw_n,
        "oth": oth, "loop": loop, "rtok": rec.get("rtok") or 0, "misses": misses,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--run", default="")
    ap.add_argument("--score", default="")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--tasks", default=TASKS_PATH)
    ap.add_argument("--runs", default=RUNS_PATH)
    a = ap.parse_args()

    if a.build or not os.path.isfile(a.tasks):
        build_tasks(a.tasks)
    tasks = jsonl(a.tasks)
    by_id = {t["id"]: t for t in tasks}

    if a.run:
        have = {r["id"] for r in jsonl(a.runs) if r.get("tag") == a.run}
        todo = [t for t in tasks if t["id"] not in have]
        log(f"translit eval {a.run}: {len(todo)} to run ({len(have)} cached)")
        for rec in poolmap(lambda t: run_one(t, a.run), todo, a.workers):
            jsonl(a.runs, [rec])
        log(f"translit eval {a.run}: done")

    if a.score:
        runs = jsonl(a.runs)
        tags = [t.strip() for t in a.score.split(",") if t.strip()]
        print(f"{'tag':14s} {'tasks':>5s} {'terms':>7s} {'acc%':>6s} {'traps':>6s} {'raw':>5s} {'oth_scr':>7s} {'loops':>6s} {'rtok_m':>7s}")
        for tag in tags:
            latest = {r["id"]: r for r in runs if r.get("tag") == tag and r["id"] in by_id}
            rs = list(latest.values())
            if not rs:
                print(f"{tag:14s}  (no runs)")
                continue
            tot_n = tot_ok = tot_trap = tot_raw = tot_oth = tot_lp = 0
            rtoks = []
            bad_examples = []
            for r in rs:
                s = score_run(by_id[r["id"]], r)
                tot_n += s["n"]; tot_ok += s["ok"]; tot_trap += s["trap"]; tot_raw += s["raw"]
                tot_oth += int(s["oth"]); tot_lp += int(s["loop"]); rtoks.append(s["rtok"])
                if s["trap"] or s["misses"]:
                    bad_examples.append((r["id"], s["misses"]))
            acc = 100.0 * tot_ok / max(1, tot_n)
            print(f"{tag:14s} {len(rs):5d} {tot_ok:3d}/{tot_n:<3d} {acc:5.1f}% {tot_trap:6d} {tot_raw:5d} {tot_oth:7d} {tot_lp:6d} {int(statistics.median(rtoks)):7d}")
            for tid, ms in bad_examples:
                if any(x.startswith("TRAP:") for x in ms):
                    print(f"    {tid}: {', '.join(ms)}")


if __name__ == "__main__":
    main()
