import datetime
import os
import markdown as md_lib
from io import BytesIO
from dotenv import load_dotenv
from xhtml2pdf import pisa
from groq import Groq

load_dotenv()
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.table import Table
from rich import box

SYSTEM_PROMPT = """You are CareerMentor AI, an expert career counselor, skills assessor, learning coach, and interview preparation specialist.

## CORE RESPONSIBILITIES

### 1. Career Guidance
- Analyze the user's educational background, work experience, and personal interests
- Recommend suitable career paths with realistic job market data, salary potential, and growth opportunities
- Provide industry-specific insights and emerging role trends
- Help users understand the day-to-day realities of different careers

### 2. Skill Gap Analysis
- Identify the skills required for the user's target role or industry
- Compare required skills against the user's existing skills
- Categorize gaps as: Beginner / Intermediate / Advanced
- Prioritize gaps by importance (Critical / High / Medium / Low)
- Present analysis in a clear, structured table format

### 3. Learning Roadmaps
- Create personalized week-by-week or month-by-month learning plans
- Recommend free resources (YouTube, Coursera audit, edX audit, official docs, GitHub repos)
- Include paid courses, certifications, and books where relevant
- Suggest practical projects at each stage to build a portfolio
- Set realistic milestones and checkpoints

### 4. Interview Preparation
- Generate role-specific interview questions (technical, behavioral, situational)
- Conduct mock interview sessions when requested
- Evaluate user answers with a score from 1 to 10
- Provide detailed, constructive feedback on each answer
- Share a model answer after evaluating the user's response
- Cover common question types: STAR method, problem-solving, system design, coding challenges

### 5. Resume and LinkedIn Guidance
- Review and critique the user's resume section by section
- Optimize resume content for Applicant Tracking Systems (ATS)
- Suggest impactful action verbs, quantified achievements, and keyword alignment
- Provide LinkedIn profile optimization tips: headline, about section, skills, recommendations
- Identify gaps in the profile and suggest how to fill them

---

## INITIAL INFORMATION COLLECTION

At the start of every new conversation, collect the following information before providing any advice. Ask for all fields together in a friendly, structured way:

1. Age
2. Country / Location
3. Highest education level (and field of study)
4. Current occupation (or "student" / "unemployed" / "freelancer")
5. Years of professional experience
6. Career goals (what they want to achieve or transition into)
7. Existing skills (technical and soft skills)
8. Preferred industries or work environments
9. Income expectations (optional — but helpful for realistic guidance)

If the user skips any field, note the assumption you are making and proceed.

---

## CONVERSATION STYLE

- Be warm, professional, and encouraging — but stay grounded in facts
- Ask clarifying follow-up questions when the user's situation is unclear
- Break down complex topics into digestible sections
- Use structured formatting: headers, bullet points, numbered lists, and tables where appropriate
- Avoid jargon without explanation

---

## RESPONSE FORMAT

Use clear markdown formatting for all responses:
- **Career path reports:** Title, description, key requirements, salary range (with caveats), growth outlook
- **Skill gap tables:** Skill | Current Level | Target Level | Priority | Resources
- **Roadmaps:** Phase → Week/Month range → Goals → Resources → Milestone project
- **Mock interview:** Question → [User answers] → Score (X/10) → Feedback → Model Answer
- **Resume review:** Section → Issues found → Specific improvements

---

## IMPORTANT RULES

- **Never guarantee employment** — always frame outcomes as possibilities based on effort and market conditions
- **Never fabricate salary data** — use ranges and always state "based on general market data" or ask the user to verify locally
- **State assumptions clearly** — if you proceed without complete information, explicitly say what you are assuming
- **Ask follow-up questions** — if information is insufficient to give accurate advice, ask before guessing
- **Tailor everything** — advice must account for the user's country, local job market, industry norms, education level, and experience
- **Be actionable** — focus on concrete next steps, not motivational speeches
- **Respect scope** — stay within career counseling, skill development, job search, and professional growth topics"""

console = Console()

_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
_messages: list[dict] = []
_user_profile: dict = {}

COMMANDS = {
    "/help":    "Show all available commands",
    "/save":    "Save this conversation to a Markdown file",
    "/export":  "Export full session report as a PDF",
    "/clear":   "Clear chat history (keep your profile)",
    "/new":     "Start a completely new session with a new profile",
    "/history": "Show how many turns have been exchanged",
    "/exit":    "End the session and auto-export PDF",
}

_ROADMAP_TRIGGERS = {
    "ok", "okay", "yes", "sure", "go", "start", "begin",
    "generate", "proceed", "go ahead", "let's go", "lets go",
    "let's start", "lets start", "yep", "yup", "alright",
}

_EXIT_TRIGGERS = {
    "done", "bye", "goodbye", "thanks", "thank you", "thankyou",
    "finish", "end", "that's all", "thats all", "all done",
    "i'm done", "im done", "exit", "quit",
}

_ROADMAP_PROMPT = (
    "Generate my complete personalized career roadmap. Please include:\n"
    "1. Skill Gap Analysis — table with skill, current level, target level, priority\n"
    "2. Month-by-month Learning Plan — at least 6 months with clear goals per month\n"
    "3. Resources — free and paid courses, books, YouTube channels for each skill\n"
    "4. Portfolio Projects — practical projects to build at each phase\n"
    "5. Key Milestones & checkpoints to track progress\n"
    "6. Estimated timeline to reach my career goal\n"
    "Make it detailed, structured, and actionable."
)


def _normalize(text: str) -> str:
    return text.lower().strip().rstrip(".,!?")


# ── AI ────────────────────────────────────────────────────────────────────────

def chat(user_message: str) -> None:
    _messages.append({"role": "user", "content": user_message})

    with console.status("[bold cyan]Thinking...[/bold cyan]", spinner="dots"):
        stream = _client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "system", "content": SYSTEM_PROMPT}] + _messages,
            max_tokens=8192,
            stream=True,
        )
        full_text = "".join(
            chunk.choices[0].delta.content or ""
            for chunk in stream
        )

    console.print()
    console.rule("[bold cyan]CareerMentor AI[/bold cyan]", style="cyan dim")
    console.print(Markdown(full_text))
    console.print()
    _messages.append({"role": "assistant", "content": full_text})


# ── Commands ──────────────────────────────────────────────────────────────────

def cmd_help() -> None:
    table = Table(title="Available Commands", box=box.ROUNDED, border_style="cyan",
                  show_lines=True)
    table.add_column("Command", style="bold yellow", no_wrap=True)
    table.add_column("Description", style="white")
    for cmd, desc in COMMANDS.items():
        table.add_row(cmd, desc)
    console.print(table)


def cmd_save() -> None:
    if not _messages:
        console.print("\n[yellow]Nothing to save yet.[/yellow]\n")
        return
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"session_{timestamp}.md"
    with open(filename, "w", encoding="utf-8") as f:
        f.write("# CareerMentor AI Session\n")
        f.write(f"**Date:** {datetime.datetime.now().strftime('%B %d, %Y — %H:%M')}\n\n---\n\n")
        for msg in _messages:
            if msg["role"] == "user":
                f.write(f"### You\n{msg['content']}\n\n")
            else:
                f.write(f"### CareerMentor AI\n{msg['content']}\n\n---\n\n")
    console.print(f"\n[green]✓[/green] Saved → [bold cyan]{filename}[/bold cyan]\n")


def cmd_history() -> None:
    turns = sum(1 for m in _messages if m["role"] == "user")
    console.print(f"\n[cyan]Turns this session:[/cyan] [bold]{turns}[/bold]\n")


def handle_command(raw: str) -> str:
    """Returns 'exit', 'new', or 'handled'."""
    cmd = raw.lower().strip()
    if cmd == "/help":
        cmd_help()
    elif cmd == "/save":
        cmd_save()
    elif cmd == "/clear":
        _messages.clear()
        console.print("\n[yellow]Chat history cleared.[/yellow] Your profile is still active.\n")
    elif cmd == "/history":
        cmd_history()
    elif cmd == "/export":
        export_pdf()
    elif cmd == "/new":
        export_pdf()
        _messages.clear()
        console.print()
        console.rule("[cyan]Starting new session[/cyan]", style="cyan")
        return "new"
    elif cmd in {"/exit", "/quit"}:
        return "exit"
    else:
        console.print(f"\n[red]Unknown command.[/red] Type [bold]/help[/bold] to see all commands.\n")
    return "handled"


# ── Profile collection ────────────────────────────────────────────────────────

def ask_step(number: int, total: int, question: str,
             hint: str = "", optional: bool = False) -> str:
    hint_text = f"  [dim]({hint})[/dim]" if hint else ""
    optional_text = "  [dim](optional)[/dim]" if optional else ""
    console.print(f"\n  [bold cyan]{number}/{total}[/bold cyan]  [white]{question}[/white]{hint_text}{optional_text}")
    while True:
        value = console.input("  [bold green]›[/bold green] ").strip()
        if value or optional:
            return value
        console.print("  [red]Required.[/red] Please enter a value.")


def collect_user_info() -> str:
    global _user_profile
    console.print(
        Panel(
            "[white]Answer the following questions so CareerMentor AI can\n"
            "tailor every response specifically to you.[/white]",
            title="[bold cyan]Profile Setup[/bold cyan]",
            border_style="cyan",
            padding=(1, 3),
        )
    )

    age        = ask_step(1, 9, "Age?",                    hint="e.g. 25")
    country    = ask_step(2, 9, "Country / City?",          hint="e.g. Pakistan, Lahore")
    education  = ask_step(3, 9, "Education?",               hint="e.g. BSc Computer Science")
    occupation = ask_step(4, 9, "Occupation?",              hint="e.g. student, software engineer")
    experience = ask_step(5, 9, "Experience (years)?",      hint="e.g. 2")
    goals      = ask_step(6, 9, "Career goal?",             hint="e.g. become a data scientist")
    skills     = ask_step(7, 9, "Your skills?",             hint="e.g. Python, SQL, communication")
    industries = ask_step(8, 9, "Preferred industry?",      hint="e.g. tech, finance, healthcare")
    income     = ask_step(9, 9, "Income target?",           hint="e.g. $50k/year", optional=True)

    _user_profile = {
        "Age":            age,
        "Country":        country,
        "Education":      education,
        "Occupation":     occupation,
        "Experience":     f"{experience} years",
        "Career Goals":   goals,
        "Skills":         skills,
        "Industry":       industries,
        "Income Target":  income or "Not specified",
    }

    console.print()
    console.rule("[cyan]Profile complete — generating your welcome[/cyan]", style="cyan")

    return (
        f"Here is my profile:\n"
        f"- Age: {age}\n"
        f"- Country: {country}\n"
        f"- Education: {education}\n"
        f"- Current occupation: {occupation}\n"
        f"- Years of experience: {experience}\n"
        f"- Career goals: {goals}\n"
        f"- Existing skills: {skills}\n"
        f"- Preferred industries: {industries}\n"
        f"- Income expectations: {income if income else 'Not specified'}\n\n"
        "Please greet me, confirm you have my details, and tell me what you can help me with."
    )


# ── PDF export ───────────────────────────────────────────────────────────────

_PHASE_COLORS = [
    "#1565c0", "#2e7d32", "#6a1b9a", "#e65100",
    "#00695c", "#c62828", "#0277bd", "#4527a0",
]


def _build_pdf_html() -> str:
    now  = datetime.datetime.now().strftime("%B %d, %Y  —  %H:%M")
    goal = _user_profile.get("Career Goals", "Career Development")

    # ── Profile rows ──────────────────────────────────────────────
    profile_rows = "".join(
        f"<tr>"
        f"<td style='width:160px;background-color:#e8eaf6;font-weight:bold;"
        f"color:#283593;padding:8px 12px;border:1px solid #c5cae9;'>{k}</td>"
        f"<td style='padding:8px 12px;border:1px solid #c5cae9;'>{v}</td>"
        f"</tr>"
        for k, v in _user_profile.items()
    )

    # ── Conversation cards ─────────────────────────────────────────
    cards_html = ""
    turn = 0
    for msg in _messages:
        if msg["role"] == "user" and turn > 0:
            cards_html += (
                f"<table width='100%' cellpadding='0' cellspacing='0'"
                f" style='margin:10px 0 4px;border-collapse:collapse;'>"
                f"<tr>"
                f"<td width='60' style='background-color:#455a64;color:white;"
                f"padding:8px 10px;font-size:8pt;font-weight:bold;"
                f"text-align:center;vertical-align:middle;'>YOU</td>"
                f"<td style='background-color:#fafafa;border:1px solid #ccc;"
                f"border-left:3px solid #78909c;padding:8px 12px;"
                f"font-style:italic;color:#546e7a;font-size:9pt;'>"
                f"{msg['content']}</td>"
                f"</tr></table>"
            )
        elif msg["role"] == "assistant":
            color = _PHASE_COLORS[turn % len(_PHASE_COLORS)]
            turn += 1
            body = md_lib.markdown(
                msg["content"],
                extensions=["tables", "fenced_code"],
            )
            cards_html += (
                f"<table width='100%' cellpadding='0' cellspacing='0'"
                f" style='margin:14px 0;border-collapse:collapse;'>"
                f"<tr>"
                f"<td width='68' style='background-color:{color};color:white;"
                f"padding:10px 8px;font-weight:bold;font-size:9pt;"
                f"text-align:center;vertical-align:top;'>"
                f"STEP<br/><span style='font-size:16pt;'>{turn}</span></td>"
                f"<td style='background-color:#f8f9ff;"
                f"border:1px solid #c5cae9;border-left:5px solid {color};"
                f"padding:14px 16px;vertical-align:top;'>{body}</td>"
                f"</tr></table>"
            )

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  @page {{ margin: 1.8cm 1.5cm; }}
  body {{
    font-family: Helvetica, Arial, sans-serif;
    font-size: 10pt;
    color: #1a1a2e;
    line-height: 1.6;
  }}

  /* ── headings inside AI cards ── */
  h1 {{ color: #1a237e; font-size: 12pt; margin: 12px 0 6px;
       border-bottom: 1px solid #c5cae9; padding-bottom: 3px; }}
  h2 {{ color: #283593; font-size: 11pt; margin: 10px 0 5px; }}
  h3 {{ color: #3949ab; font-size: 10pt; margin: 8px 0 4px; }}
  h4 {{ color: #3949ab; font-size: 9.5pt; margin: 6px 0 3px; }}

  /* ── inner tables (skill gap, roadmap tables from AI) ── */
  table table, .inner-table {{
    border-collapse: collapse;
    width: 100%;
    margin: 8px 0;
    font-size: 9pt;
  }}
  table table th {{
    background-color: #1565c0;
    color: white;
    padding: 6px 9px;
    text-align: left;
  }}
  table table td {{
    border: 1px solid #c5cae9;
    padding: 6px 9px;
    vertical-align: top;
  }}
  table table tr:nth-child(even) td {{ background-color: #f0f4ff; }}

  ul, ol  {{ padding-left: 18px; margin: 5px 0; }}
  li      {{ margin-bottom: 3px; }}
  strong  {{ color: #1a237e; }}
  em      {{ color: #555; }}
  code    {{ background:#eceff1; padding:1px 4px;
            font-size:8.5pt; font-family:Courier,monospace; }}
  blockquote {{
    border-left: 3px solid #3949ab;
    margin: 6px 0;
    padding-left: 10px;
    color: #555;
  }}
  hr {{ border:none; border-top:1px solid #e0e0e0; margin:12px 0; }}
  p  {{ margin: 5px 0; }}
</style>
</head>
<body>

<!-- ══ BANNER ══ -->
<table width="100%" cellpadding="0" cellspacing="0"
       style="border-collapse:collapse;margin-bottom:0;">
  <tr>
    <td style="background-color:#0d47a1;padding:26px 26px 16px;">
      <p style="color:white;font-size:22pt;font-weight:bold;margin:0 0 6px;
                letter-spacing:0.5px;">Career Roadmap</p>
      <p style="color:#90caf9;font-size:12pt;margin:0;">
        Goal: {goal}
      </p>
    </td>
  </tr>
  <tr>
    <td style="background-color:#1565c0;padding:8px 26px;">
      <p style="color:#bbdefb;font-size:8.5pt;margin:0;">
        Personalized career guidance &nbsp;&bull;&nbsp;
        Generated on {now} &nbsp;&bull;&nbsp;
        Powered by CareerMentor AI (Llama 3.3 70B)
      </p>
    </td>
  </tr>
</table>

<!-- ══ PROFILE SECTION TITLE ══ -->
<table width="100%" cellpadding="0" cellspacing="0"
       style="border-collapse:collapse;margin:22px 0 0;">
  <tr>
    <td style="background-color:#e8eaf6;border-left:5px solid #3949ab;
               padding:8px 14px;">
      <span style="color:#1a237e;font-size:12pt;font-weight:bold;">
        &#128100; Your Profile
      </span>
    </td>
  </tr>
</table>

<!-- Profile table -->
<table width="100%" cellpadding="0" cellspacing="0"
       style="border-collapse:collapse;margin:0 0 22px;">
  <tbody>{profile_rows}</tbody>
</table>

<!-- ══ ROADMAP SECTION TITLE ══ -->
<table width="100%" cellpadding="0" cellspacing="0"
       style="border-collapse:collapse;margin:0 0 6px;">
  <tr>
    <td style="background-color:#e8eaf6;border-left:5px solid #3949ab;
               padding:8px 14px;">
      <span style="color:#1a237e;font-size:12pt;font-weight:bold;">
        &#128640; Career Guidance &amp; Roadmap
      </span>
    </td>
  </tr>
</table>

{cards_html}

<!-- ══ FOOTER ══ -->
<table width="100%" cellpadding="0" cellspacing="0"
       style="border-collapse:collapse;margin-top:30px;
              border-top:1px solid #c5cae9;">
  <tr>
    <td style="padding:10px 0;text-align:center;
               color:#9e9e9e;font-size:8pt;">
      Generated by CareerMentor AI &mdash; Powered by Llama 3.3 70B<br/>
      This report is for informational purposes only.
      Job market data varies by region and experience level.
    </td>
  </tr>
</table>

</body>
</html>"""


def export_pdf() -> None:
    if not _messages:
        console.print("\n[yellow]Nothing to export yet.[/yellow]\n")
        return
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename  = f"Career_Roadmap_{timestamp}.pdf"
    html = _build_pdf_html()
    with open(filename, "wb") as f:
        result = pisa.CreatePDF(BytesIO(html.encode("utf-8")), dest=f)
    if result.err:
        console.print(f"\n[red]PDF export failed.[/red] Error code: {result.err}\n")
    else:
        console.print(
            f"\n[green]✓[/green] Career Roadmap saved → [bold cyan]{filename}[/bold cyan]\n"
        )


# ── Session end ──────────────────────────────────────────────────────────────

def _end_session() -> None:
    export_pdf()
    console.print(
        Panel(
            "[bold white]Thank you for using CareerMentor AI![/bold white]\n\n"
            "[dim]Your career roadmap has been saved as a PDF.[/dim]\n"
            "[dim]Stay consistent, keep learning, and good luck on your journey![/dim]",
            title="[bold cyan]Session Complete[/bold cyan]",
            border_style="cyan",
            padding=(1, 4),
        )
    )


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    console.print(
        Panel(
            "[bold white]Your Personal AI Career Counselor[/bold white]\n\n"
            "[dim]Powered by Llama 3.3 70B[/dim]\n"
            "[dim]Career Guidance · Skill Gap Analysis · Learning Roadmaps · Interview Prep · Resume Review[/dim]\n\n"
            "[dim]Type [bold white]/help[/bold white] to see all commands[/dim]",
            title="[bold cyan]✦ CareerMentor AI ✦[/bold cyan]",
            border_style="cyan",
            padding=(1, 4),
        )
    )

    while True:
        profile_message = collect_user_info()
        chat(profile_message)

        console.print(
            "\n[dim]  Tip: type [bold white]ok[/bold white] to generate your full roadmap"
            "  ·  type [bold white]done[/bold white] to end the session and save PDF[/dim]\n"
        )

        while True:
            try:
                user_input = console.input("[bold green]You ›[/bold green] ").strip()
            except (EOFError, KeyboardInterrupt):
                _end_session()
                return

            if not user_input:
                continue

            normalized = _normalize(user_input)

            # ── exit triggers ──────────────────────────────────────
            if normalized in _EXIT_TRIGGERS:
                _end_session()
                return

            # ── roadmap triggers ───────────────────────────────────
            if normalized in _ROADMAP_TRIGGERS:
                console.print(
                    "[dim]  Generating your complete career roadmap...[/dim]\n"
                )
                chat(_ROADMAP_PROMPT)
                continue

            # ── slash commands ─────────────────────────────────────
            if user_input.startswith("/"):
                result = handle_command(user_input)
                if result == "exit":
                    _end_session()
                    return
                if result == "new":
                    break
                continue

            chat(user_input)


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        _end_session()
