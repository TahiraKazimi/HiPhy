
# Uses both the caption AND the physics annotations from your dataset
STAGE_GENERATION_PROMPT = """You are a physics expert analyzing a video. Given the description and physics context below, decompose the physical process into distinct, ordered stages.

**Video Description:**
{caption}

**Physics Context:**
- Physics law: {phys_law}
- Physical phenomena: {phenomena}
- Duration: {duration}s

**Instructions:**
1. Identify the distinct physical stages that occur in this video, in chronological order.
2. Each stage should represent a physically meaningful transition (not just a visual change).
3. Focus on the underlying physics: forces applied, energy transfers, state changes, material interactions.
4. Use 3-7 stages (fewer for simple processes, more for complex multi-step ones).
5. Each stage name should be a concise identifier (2-4 words, snake_case).
6. Each description should specify what physical process is happening and what observable changes occur.

**Respond in this exact JSON format and nothing else:**
```json
{{
    "stages": [
        {{"stage": 1, "name": "stage_name", "description": "What physically happens and what is visually observable"}},
        {{"stage": 2, "name": "stage_name", "description": "..."}}
    ],
    "physics_domain": "one of: rigid_body, fluid_dynamics, deformation, thermodynamics, optics, biological, collision, multi_domain"
}}
```"""

STAGE_GENERATION_PROMPT_WITH_FRAMES = """You are a physics expert analyzing a video. Given the video frames, and description, decompose the physical process into distinct, ordered stages.

**Video Description:**
{caption}


**Instructions:**
1. Look at the video frames and the description carefully.
2. Identify the distinct physical stages that occur, in chronological order.
3. Each stage should represent a physically meaningful transition.
4. Focus on the underlying physics: forces, energy transfers, state changes, material interactions.
5. Use 3-7 stages.
6. Each stage name: concise, 2-4 words, snake_case.
7. Each description: what physical process happens and what is visually observable.

**Respond in this exact JSON format and nothing else:**
```json
{{
    "stages": [
        {{"stage": 1, "name": "stage_name", "description": "What physically happens and what is visually observable"}},
        {{"stage": 2, "name": "stage_name", "description": "..."}}
    ],
    "physics_domain": "one of: rigid_body, fluid_dynamics, deformation, thermodynamics, optics, biological, collision, multi_domain"
}}
```"""

