"""All text shown in the README images. Edit it here, then run ``build.py``."""

NAME = ("JESSE", "CHEN")
TAGLINE = (
    "Computer Science at Carnegie Mellon.",
    "AI, mobile, and full-stack engineering.",
)

ROLE = "Head of Agent, ScottyLabs"
ROLE_DESCRIPTION = (
    "Leading agent development across our projects while designing and building "
    "core orchestration, memory, and safety systems behind Bark."
)

# Dates, organization, job title, highlight. Highlights wrap at 42 characters, so two lines hold
# about 80.
EXPERIENCE = (
    (
        "Jun–Aug 2026",
        "Blue Shield of California",
        "Software Engineer Intern",
        "500K+ Android users, improved payment UX and auth security across 220+ endpoints.",
    ),
    (
        "Jan–May 2026",
        "Sorcea Labs",
        "Software Engineer Intern",
        "10K+ Flutter users, cut search API calls by 70%+ and homepage load time by 75%.",
    ),
    (
        "Jun 2023–Aug 2024",
        "SoftCom Lab, Cal Poly Pomona",
        "ML Research Intern",
        "First-authored peer-reviewed CV research on Parkinson’s disease management.",
    ),
)

# File name, project name, description, highlight.
PROJECTS = (
    (
        "bark",
        "Bark",
        "An AI assistant for the CMU community, integrating live campus data, "
        "dynamic tool selection, and memory for personalized assistance.",
        "44% fewer input tokens",
    ),
    (
        "parkiwell",
        "ParkiWell",
        "A Parkinson’s care platform combining daily health management with "
        "on-device 3D CV to assess exercise form and provide real-time feedback.",
        "29 ms p95 processing latency",
    ),
    (
        "cmumaps",
        "CMUMaps",
        "CMU’s campus navigation platform, powered by a custom geospatial "
        "pipeline mapping buildings, floors, and entrances from OSM and ArcGIS data.",
        "12K+ users, 15K+ map nodes",
    ),
)

# Category, then (logo file, label) pairs in display order. Each category fills two rows of four.
STACK = (
    (
        "Languages",
        (
            ("python", "Python"),
            ("typescript", "TypeScript"),
            ("javascript", "JavaScript"),
            ("java", "Java"),
            ("kotlin", "Kotlin"),
            ("swift", "Swift"),
            ("dart", "Dart"),
            ("cplusplus", "C++"),
        ),
    ),
    (
        "Application Development",
        (
            ("flutter", "Flutter"),
            ("react", "React"),
            ("nextdotjs", "Next.js"),
            ("nodedotjs", "Node.js"),
            ("android", "Android"),
            ("supabase", "Supabase"),
            ("firebase", "Firebase"),
            ("vercel", "Vercel"),
        ),
    ),
    (
        "AI & Infrastructure",
        (
            ("langgraph", "LangGraph"),
            ("fastapi", "FastAPI"),
            ("modelcontextprotocol", "MCP"),
            ("postgresql", "PostgreSQL"),
            ("redis", "Redis"),
            ("docker", "Docker"),
            ("aws", "AWS"),
            ("githubactions", "Actions"),
        ),
    ),
)

LINKS = ("portfolio", "linkedin", "email")
