%% mtpreport.cls
%% A simple LaTeX class for the MTP Phase 1 Report,
%% Department of Computer Science and Engineering, IIT Madras.
%%
%% Students should not need to edit this file. Fill in your details in main.tex.

\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{mtpreport}[2026/10/31 MTP Phase 1 Report, CSE IIT Madras]

\LoadClass[12pt,a4paper,oneside]{report}

% ---------------------------------------------------------------------------
% Packages
% ---------------------------------------------------------------------------
\RequirePackage[T1]{fontenc}
\RequirePackage{mathptmx}                 % Times-like text and maths
\RequirePackage{amsmath,amssymb,amsthm}
\RequirePackage{graphicx}
\RequirePackage{booktabs}                 % clean tables
\RequirePackage{array}
\RequirePackage[margin=1in,left=1.5in]{geometry}  % extra left margin for binding
\RequirePackage{setspace}
\RequirePackage[font=small,labelfont=bf,margin=0.5in]{caption}
\RequirePackage{subcaption}
\RequirePackage{enumitem}
\RequirePackage[round,authoryear]{natbib} % BibTeX citations: \citet{}, \citep{}
\RequirePackage{titlesec}
\RequirePackage{tocloft}
\RequirePackage[hidelinks]{hyperref}

\onehalfspacing
\setlength{\parskip}{6pt}
\setlength{\parindent}{0pt}

% ---------------------------------------------------------------------------
% Report details (set these in main.tex)
% ---------------------------------------------------------------------------
\newcommand{\reporttitle}[1]{\gdef\@reporttitle{#1}}
\newcommand{\studentname}[1]{\gdef\@studentname{#1}}
\newcommand{\rollnumber}[1]{\gdef\@rollnumber{#1}}
\newcommand{\guidename}[1]{\gdef\@guidename{#1}}
\newcommand{\guidedesignation}[1]{\gdef\@guidedesignation{#1}}
\newcommand{\submissionmonth}[1]{\gdef\@submissionmonth{#1}}
\reporttitle{Report Title}
\studentname{Full Name}
\rollnumber{CS25M000}
\guidename{Dr. Guide Name}
\guidedesignation{Professor}
\submissionmonth{\monthname\ \the\year}
\newcommand{\monthname}{\ifcase\month\or January\or February\or March\or April\or May\or June\or July\or August\or September\or October\or November\or December\fi}

\newcommand{\deptname}{Department of Computer Science and Engineering}

% ---------------------------------------------------------------------------
% Chapter and section headings (centred, upper case, as in iitmdissertation)
% ---------------------------------------------------------------------------
\titleformat{\chapter}[display]
  {\normalfont\bfseries\centering}
  {\Large\MakeUppercase{\chaptertitlename}\ \thechapter}
  {16pt}
  {\Large\MakeUppercase}
\titlespacing*{\chapter}{0pt}{0pt}{30pt}
\titleformat{\section}{\normalfont\large\bfseries}{\thesection}{0.6em}{\MakeUppercase}
\titleformat{\subsection}{\normalfont\normalsize\bfseries}{\thesubsection}{0.6em}{}
\setcounter{secnumdepth}{2}
\setcounter{tocdepth}{2}

% Table of contents
\renewcommand{\contentsname}{CONTENTS}
\renewcommand{\cfttoctitlefont}{\hfill\Large\bfseries}
\renewcommand{\cftaftertoctitle}{\hfill}
\renewcommand{\cftchapfont}{\bfseries}
\renewcommand{\cftchappresnum}{CHAPTER~}
\setlength{\cftchapnumwidth}{6.5em}
\renewcommand{\cftchapleader}{\cftdotfill{\cftdotsep}}

% Bibliography heading
\renewcommand{\bibname}{BIBLIOGRAPHY}
\setlength{\bibsep}{6pt}

% Theorem-like environments
\newtheorem{theorem}{Theorem}[chapter]
\newtheorem{lemma}[theorem]{Lemma}
\newtheorem{definition}[theorem]{Definition}

% Heading for unnumbered front-matter pages (centred)
\newcommand{\frontheading}[1]{%
  \begin{center}{\Large\bfseries #1}\end{center}\vspace{12pt}}

% ---------------------------------------------------------------------------
% Title page
% ---------------------------------------------------------------------------
\newcommand{\maketitlepage}{%
  \begin{titlepage}
    \newgeometry{margin=1in,left=1.5in,top=0.8in}
    \thispagestyle{empty}
    \noindent
    \begin{minipage}[c]{0.19\textwidth}
      \includegraphics[width=\linewidth]{logos/cse-logo.png}
    \end{minipage}%
    \hfill
    \begin{minipage}[c]{0.79\textwidth}
      \raggedleft\small
      \MakeUppercase{\deptname}\\
      INDIAN INSTITUTE OF TECHNOLOGY MADRAS\\
      CHENNAI -- 600036
    \end{minipage}

    \vspace{10pt}
    \noindent\rule{\textwidth}{2pt}

    \vspace{0.6in}
    \begin{center}
      {\LARGE\bfseries \@reporttitle\par}

      \vspace{0.5in}
      \includegraphics[width=0.36\textwidth]{logos/iitm-logo.jpg}

      \vspace{0.5in}
      {\itshape An MTP Phase 1 Report}\\[4pt]
      {\itshape Submitted by}\\[6pt]
      {\bfseries \MakeUppercase{\@studentname}}\\[2pt]
      (\@rollnumber)

      \vspace{0.35in}
      {\itshape In partial fulfilment of the requirements of the}\\[4pt]
      {\itshape M.Tech Project towards the degree of}\\[6pt]
      {\bfseries MASTER OF TECHNOLOGY}

      \vfill
      \@submissionmonth
    \end{center}
    \restoregeometry
  \end{titlepage}
}

% ---------------------------------------------------------------------------
% Certificate page
% ---------------------------------------------------------------------------
\newcommand{\makecertificate}{%
  \clearpage
  \setcounter{page}{2}% titlepage resets the counter
  \thispagestyle{empty}
  \frontheading{MTP PHASE 1 REPORT CERTIFICATE}
  This is to undertake that the MTP Phase 1 Report titled
  \textbf{\MakeUppercase{\@reporttitle}}, submitted by me to the Indian
  Institute of Technology Madras, is a bona fide record of the work done by
  me during Phase 1 of my M.Tech Project, under the supervision of
  \@guidename. This report is submitted for the Phase 1 evaluation of the
  M.Tech Project, which forms part of the requirements towards the degree of
  Master of Technology. The contents of this report, in full or in parts, have
  not been submitted to any other Institute or University for the award of any
  degree or diploma.

  \vspace{0.8in}
  \noindent
  \begin{minipage}[t]{0.48\textwidth}
    Chennai 600036\\
    Date: \@submissionmonth
  \end{minipage}%
  \hfill
  \begin{minipage}[t]{0.45\textwidth}
    \raggedleft
    \rule{0.8\linewidth}{0.4pt}\\
    \@studentname\\
    (\@rollnumber)
  \end{minipage}

  \vspace{0.8in}
  \noindent
  \begin{minipage}[t]{0.8\textwidth}
    \rule{0.45\linewidth}{0.4pt}\\
    \@guidename\\
    MTP Guide\\
    \@guidedesignation\\
    \deptname\\
    IIT Madras
  \end{minipage}
  \clearpage
}

% ---------------------------------------------------------------------------
% Abstract
% ---------------------------------------------------------------------------
\newcommand{\keywords}[1]{\gdef\@keywords{#1}}
\keywords{}
\renewenvironment{abstract}{%
  \clearpage
  \pagenumbering{roman}% front matter numbered i, ii, ...
  \chapter*{ABSTRACT}
  \addcontentsline{toc}{chapter}{ABSTRACT}
  \ifx\@keywords\@empty\else
    \noindent\textbf{KEYWORDS:}\ \@keywords\par\vspace{12pt}
  \fi
}{\clearpage}

\endinput
