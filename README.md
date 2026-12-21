# AI Interview Coach

An AI-powered interview preparation platform that provides personalized interview simulations, intelligent feedback, voice-based responses, and performance analytics.

## Project Overview

AI Interview Coach helps students and job seekers prepare for technical and behavioral interviews through interactive practice sessions and personalized assessments.

The application integrates Google's Gemini API with Python and Streamlit to deliver an interactive interview preparation experience.

## Key Features

- Personalized AI-generated interview questions
- Technical, behavioral, and general interview modes
- Adjustable difficulty levels
- Resume-based question generation
- Job description personalization
- Voice recording and speech-to-text transcription
- Structured answer evaluation
- Full multi-question mock interviews
- Performance analytics and interactive visualizations
- Interview history and persistent data storage
- Downloadable PDF performance reports
- CSV performance history export

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application logic |
| Streamlit | Interactive user interface |
| Google Gemini API | AI generation and evaluation |
| SQLite | Persistent data storage |
| Pandas | Data processing and analytics |
| Plotly | Interactive visualizations |
| PyPDF | Resume text extraction |
| ReportLab | PDF report generation |
| Git and GitHub | Version control |

## System Architecture

User Interface (Streamlit)
    |
    v
Application Logic (Python)
    |
    +-- Gemini API
    |   +-- Question Generation
    |   +-- Answer Evaluation
    |   +-- Audio Transcription
    |
    +-- SQLite Database
    |   +-- Interview History
    |   +-- Performance Records
    |
    +-- Analytics and Reporting
        +-- Plotly Visualizations
        +-- PDF Reports
        +-- CSV Export

## Installation

Clone the repository:

```bash
git clone https://github.com/SnarnoldUofT/AI-Interview-Coach.git
cd AI-Interview-Coach
```

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file and configure your Gemini API key using the environment variable expected by the application.

Run the application:

```bash
python -m streamlit run app.py
```

## Engineering Concepts

This project explores:

- Generative AI integration
- Multimodal AI applications
- API communication
- Prompt engineering
- Structured data processing
- Relational database management
- Session state management
- Data visualization
- Automated document generation
- Environment variable management
- Version control

## Privacy and Limitations

Interview responses, recordings, resume text, and job descriptions may be processed by the Gemini API.

API credentials and local interview databases are excluded from version control.

AI-generated evaluations are intended for educational and interview preparation purposes, not professional hiring decisions.

The current version is designed for local use. Public multi-user deployment requires additional privacy and security controls.

## Future Enhancements

- Adaptive follow-up questions
- Personalized learning recommendations
- User authentication
- Cloud database integration
- Multi-user support
- Automated testing

## Author

Sneha Nair

Computer Engineering Student
University of Toronto
