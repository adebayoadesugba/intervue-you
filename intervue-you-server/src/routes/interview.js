const express = require("express");
const router = express.Router();
const Session = require("../models/Session");
const OpenAI = require("openai");
const jwt = require("jsonwebtoken");

const openai = new OpenAI({ apiKey: process.env.OPENAI_API_KEY });
const FASTAPI_BASE_URL = process.env.FASTAPI_URL || "http://127.0.0.1:8000";

function extractUserId(req) {
  const authHeader = req.headers.authorization;
  if (authHeader && authHeader.startsWith("Bearer ")) {
    try {
      const token = authHeader.split(" ")[1];
      if (token && process.env.JWT_SECRET) {
        const decoded = jwt.verify(token, process.env.JWT_SECRET);
        // Returns user ID as string
        const id = decoded.id || decoded._id || decoded.userId || decoded.sub || null;
        return id ? String(id) : null;
      }
    } catch (e) {
      return null;
    }
  }
  return null;
}

// Helper to normalize frontend inputs into strict FastAPI StartRequest schema
function buildFastApiPayload(reqBody) {
  const { role, category, mode, minutes, experienceLevel, stack, cv } = reqBody;

  const targetCategory = (category || role || "frontend").toLowerCase().trim();
  const targetDifficulty = (experienceLevel || "junior").toLowerCase().trim();
  const targetStack = Array.isArray(stack) && stack.length > 0 ? stack : ["core"];
  
  const targetMode = mode === "audio" ? "voice" : (mode || "text");
  const numMinutes = Math.max(1, Math.min(60, Number(minutes) || 10));

  return {
    category: targetCategory,
    difficulty: targetDifficulty,
    stack: targetStack,
    mode: targetMode,
    time_limit_minutes: numMinutes,
    cv_text: cv && cv.trim() ? cv.trim() : null,
  };
}

// Automatically prunes history to keep only the 20 most recent sessions
async function enforceSessionLimit(userId) {
  if (!userId) return;
  try {
    const sessions = await Session.find({ userId }).sort({ createdAt: -1 });
    if (sessions.length > 20) {
      const idsToDelete = sessions.slice(20).map(s => s._id);
      await Session.deleteMany({ _id: { $in: idsToDelete } });
    }
  } catch (err) {
    console.error("Failed to enforce session limit", err);
  }
}

// ==========================================
// 1. REAL-TIME STREAMING: CREATE SESSION
// ==========================================
const createSessionStreamHandler = async (req, res) => {
  try {
    const userId = extractUserId(req);
    const fastApiPayload = buildFastApiPayload(req.body);

    const fastApiRes = await fetch(`${FASTAPI_BASE_URL}/interview/start/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(fastApiPayload),
    });

    if (!fastApiRes.ok) {
      const errorText = await fastApiRes.text();
      return res.status(fastApiRes.status).json({ error: errorText });
    }

    res.setHeader("Content-Type", "text/event-stream");
    res.setHeader("Cache-Control", "no-cache");
    res.setHeader("Connection", "keep-alive");

    let fastapiSessionId = null;
    let completeQuestionText = "";

    const reader = fastApiRes.body.getReader();
    const decoder = new TextDecoder();

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      const chunk = decoder.decode(value, { stream: true });
      res.write(chunk);

      const lines = chunk.split("\n");
      for (const line of lines) {
        if (line.startsWith("data: ")) {
          try {
            const data = JSON.parse(line.slice(6));
            if (data.type === "session_created") {
              fastapiSessionId = data.session_id;
            } else if (data.type === "token") {
              completeQuestionText += data.content;
            } else if (data.type === "done") {
              const sessionData = {
                userId,
                fastapiId: fastapiSessionId || data.session_id,
                pendingQuestion: data.question || completeQuestionText,
                role: fastApiPayload.category,
                experienceLevel: fastApiPayload.difficulty,
                stack: Array.isArray(req.body.stack) && req.body.stack.length > 0 ? req.body.stack : ["core"],
                timeframe: req.body.timeframe || "",
                cv: req.body.cv || "",
                mode: req.body.mode || "text",
                minutes: fastApiPayload.time_limit_minutes,
                company: req.body.company || "",
                status: "in_progress",
                transcript: [],
              };
              const session = new Session(sessionData);
              await session.save();
              await enforceSessionLimit(userId);
            }
          } catch (e) {
            // Ignore partial SSE parses
          }
        }
      }
    }

    res.end();
  } catch (err) {
    console.error("❌ Express POST /session/stream error:", err);
    if (!res.headersSent) {
      res.status(500).json({ error: "Failed to stream session start" });
    }
  }
};
router.post(["/session/stream", "/interview/session/stream"], createSessionStreamHandler);

// ==========================================
// 2. REAL-TIME STREAMING: NEXT QUESTION
// ==========================================
const nextQuestionStreamHandler = async (req, res) => {
  try {
    const session = await Session.findById(req.params.id);
    if (!session) return res.status(404).json({ error: "Session not found" });

    const incomingTurns = req.body?.session?.turns || [];
    if (incomingTurns.length === 0) {
      return res.json({ q: session.pendingQuestion, followUp: false });
    }

    const lastTurn = incomingTurns[incomingTurns.length - 1];

    session.transcript = incomingTurns.map((t) => ({
      question: t.q,
      userAnswer: t.a,
      followUp: Boolean(t.followUp),
    }));

    const fastApiRes = await fetch(`${FASTAPI_BASE_URL}/interview/${session.fastapiId}/answer/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ answer: lastTurn.a }),
    });

    if (!fastApiRes.ok) {
      const errorText = await fastApiRes.text();
      return res.status(fastApiRes.status).json({ error: errorText });
    }

    res.setHeader("Content-Type", "text/event-stream");
    res.setHeader("Cache-Control", "no-cache");
    res.setHeader("Connection", "keep-alive");

    const reader = fastApiRes.body.getReader();
    const decoder = new TextDecoder();
    let nextQuestionText = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      const chunk = decoder.decode(value, { stream: true });
      res.write(chunk);

      const lines = chunk.split("\n");
      for (const line of lines) {
        if (line.startsWith("data: ")) {
          try {
            const data = JSON.parse(line.slice(6));
            if (data.type === "token") {
              nextQuestionText += data.content;
            } else if (data.type === "ended") {
              session.status = "completed";
              await session.save();
            } else if (data.type === "done") {
              session.pendingQuestion = data.next_question || nextQuestionText;
              await session.save();
            }
          } catch (e) {
            // Ignore partial SSE parsing issues
          }
        }
      }
    }

    res.end();
  } catch (err) {
    console.error("❌ Express next-question stream error:", err);
    if (!res.headersSent) {
      res.status(500).json({ error: "Failed to stream next question" });
    }
  }
};
router.post(["/session/:id/next-question/stream", "/interview/session/:id/next-question/stream"], nextQuestionStreamHandler);

// ==========================================
// 3. NON-STREAMING CREATE SESSION
// ==========================================
const createSessionHandler = async (req, res) => {
  try {
    const userId = extractUserId(req);
    const fastApiPayload = buildFastApiPayload(req.body);

    const fastApiRes = await fetch(`${FASTAPI_BASE_URL}/interview/start`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(fastApiPayload),
    });

    if (!fastApiRes.ok) {
      const errorText = await fastApiRes.text();
      return res.status(fastApiRes.status).json({
        error: `FastAPI rejected session initialization`,
        details: errorText,
      });
    }

    const fastApiData = await fastApiRes.json();

    const sessionData = {
      userId,
      fastapiId: fastApiData.session_id,
      pendingQuestion: fastApiData.question,
      role: fastApiPayload.category,
      experienceLevel: fastApiPayload.difficulty,
      stack: Array.isArray(req.body.stack) && req.body.stack.length > 0 ? req.body.stack : ["core"],
      timeframe: req.body.timeframe || "",
      cv: req.body.cv || "",
      mode: req.body.mode || "text",
      minutes: fastApiPayload.time_limit_minutes,
      company: req.body.company || "",
      status: "in_progress",
      transcript: [],
    };

    const session = new Session(sessionData);
    await session.save();
    await enforceSessionLimit(userId);

    return res.status(201).json({ session });
  } catch (err) {
    return res.status(500).json({ error: err.message });
  }
};
router.post(["/session", "/interview/session"], createSessionHandler);

// ==========================================
// 4. GET & DELETE SESSIONS
// ==========================================
const getAllSessionsHandler = async (req, res) => {
  try {
    const userId = extractUserId(req);
    const filter = userId ? { userId } : {};
    const sessions = await Session.find(filter).sort({ createdAt: -1 }).limit(20);
    return res.json({ sessions });
  } catch (err) {
    console.error("Error fetching sessions:", err);
    return res.status(500).json({ error: "Failed to fetch session history" });
  }
};
router.get(["/sessions", "/session", "/interview/sessions"], getAllSessionsHandler);

const getSessionHandler = async (req, res) => {
  try {
    const session = await Session.findById(req.params.id);
    if (!session) return res.status(404).json({ error: "Session not found" });
    return res.json({ session });
  } catch (err) {
    return res.status(500).json({ error: "Failed to fetch session" });
  }
};
router.get(["/session/:id", "/sessions/:id", "/interview/session/:id"], getSessionHandler);

const deleteSessionHandler = async (req, res) => {
  try {
    const id = req.params.id;

    // Check if the ID is a valid 24-character MongoDB ObjectId
    const isValidMongoId = /^[0-9a-fA-F]{24}$/.test(id);

    if (!isValidMongoId) {
      // It's a local-only session. Since the frontend already deleted it from localStorage, 
      // we just return success without touching the database.
      return res.json({ success: true, note: "Local session ignored by DB" });
    }

    const session = await Session.findByIdAndDelete(id);
    if (!session) return res.status(404).json({ error: "Session not found" });
    
    return res.json({ success: true });
  } catch (err) {
    console.error("Error deleting session:", err);
    return res.status(500).json({ error: "Failed to delete session" });
  }
};
router.delete(["/session/:id", "/sessions/:id", "/interview/session/:id"], deleteSessionHandler);

// ==========================================
// 5. NEXT QUESTION (NON-STREAMING)
// ==========================================
const nextQuestionHandler = async (req, res) => {
  try {
    const session = await Session.findById(req.params.id);
    if (!session) return res.status(404).json({ error: "Session not found" });

    const incomingTurns = req.body?.session?.turns || [];
    if (incomingTurns.length === 0) {
      return res.json({ q: session.pendingQuestion, followUp: false });
    }

    const lastTurn = incomingTurns[incomingTurns.length - 1];
    
    session.transcript = incomingTurns.map((t) => ({
      question: t.q,
      userAnswer: t.a,
      followUp: Boolean(t.followUp),
    }));

    const fastApiRes = await fetch(`${FASTAPI_BASE_URL}/interview/${session.fastapiId}/answer`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ answer: lastTurn.a }),
    });

    const fastApiData = await fastApiRes.json();
    const isFollowUp = Boolean(fastApiData.is_follow_up || fastApiData.isFollowUp || fastApiData.followUp);

    if (fastApiData.ended) {
      session.status = "completed";
      await session.save();
      return res.json({ 
        q: "That concludes our interview session. Submitting your responses for evaluation.", 
        followUp: false,
        ended: true,
        reason: fastApiData.reason || "completed"
      });
    }

    session.pendingQuestion = fastApiData.next_question;
    await session.save();

    return res.json({ 
      q: fastApiData.next_question, 
      followUp: isFollowUp,
      ended: false 
    });
  } catch (err) {
    return res.status(500).json({ error: "Failed to retrieve RAG question" });
  }
};
router.post(["/session/:id/next-question", "/interview/session/:id/next-question"], nextQuestionHandler);

// ==========================================
// 6. EVALUATION ROUTE (PYTHON REPORT)
// ==========================================
const evaluateHandler = async (req, res) => {
  try {
    const session = await Session.findById(req.params.id);
    if (!session) return res.status(404).json({ error: "Session not found" });

    // Prepare transcript array if incoming turns exist
    let formattedTranscript = session.transcript;
    const incomingTurns = req.body?.transcript;
    if (Array.isArray(incomingTurns) && incomingTurns.length > 0) {
      formattedTranscript = incomingTurns.map((t) => ({
        question: t.q,
        userAnswer: t.a,
        followUp: Boolean(t.followUp),
      }));
    }

    // Call FastAPI RAG endpoint (report_agent.py generation)
    const fastApiRes = await fetch(`${FASTAPI_BASE_URL}/interview/${session.fastapiId}/report`, {
      method: "GET",
      headers: { "Content-Type": "application/json" },
    });

    if (!fastApiRes.ok) {
      const errorText = await fastApiRes.text();
      console.error("❌ FastAPI /report fetch error:", errorText);
      return res.status(fastApiRes.status).json({ error: "Python RAG evaluation failed", details: errorText });
    }

    const fastApiData = await fastApiRes.json();
    
    // Safely unwrap report whether returned at root or under .report
    const reportData = fastApiData.report || fastApiData;
    const comps = reportData.competencies || {};

    const calculatedScores = {
      technical: comps.technical_depth?.score ?? fastApiData.scores?.technical ?? null,
      communication: comps.communication?.score ?? fastApiData.scores?.communication ?? null,
      problemSolving: comps.problem_solving?.score ?? fastApiData.scores?.problemSolving ?? null,
      teamwork: comps.teamwork?.score ?? fastApiData.scores?.teamwork ?? null,
    };

    const overallScore = reportData.overall_score ?? fastApiData.overallScore ?? 0;

    const evaluationObject = {
      overallScore,
      scores: calculatedScores,
      report: reportData,
      feedback: fastApiData.feedback || reportData.feedback || [],
    };

    // Option A: Use findByIdAndUpdate for atomic update (bypasses __v version locking)
    const updatedSession = await Session.findByIdAndUpdate(
      req.params.id,
      {
        $set: {
          transcript: formattedTranscript,
          report: reportData,
          overallScore: overallScore,
          scores: calculatedScores,
          evaluation: evaluationObject,
          status: "completed",
        },
      },
      { new: true } // Returns the updated document
    );

    return res.json({ session: updatedSession });
  } catch (err) {
    console.error("❌ Express /evaluate error:", err);
    return res.status(500).json({ error: "Failed to retrieve Python scorecard" });
  }
};

router.post(["/session/:id/evaluate", "/interview/session/:id/evaluate"], evaluateHandler);
// ==========================================
// 7. COACH ROUTE
// ==========================================
const coachHandler = async (req, res) => {
  try {
    const { message, text, chatHistory = [] } = req.body;
    const userMessage = message || text;
    if (!userMessage) return res.status(400).json({ error: "A message string is required" });

    const session = await Session.findById(req.params.id);
    if (!session) return res.status(404).json({ error: "Session not found" });

    const report = session.report || {};
    const comps = report.competencies || {};

    const systemContext = `
You are Intervue You's expert AI Executive Interview Coach and Your Name is Ade.
Coaching candidate on their interview for "${session.role}".
Calculated Scores: Overall ${session.overallScore}%. Tech: ${comps.technical_depth?.score ?? "N/A"}. Comm: ${comps.communication?.score ?? "N/A"}. Problem Solving: ${comps.problem_solving?.score ?? "N/A"}. Teamwork: ${comps.teamwork?.score ?? "N/A"}.
Executive Summary: ${report.overall_summary || "N/A"}
Provide actionable coaching advice based strictly on their transcript and report.
Make sure it is well structured, short and concise, and clear recommendations. 
Avoid generic advice. Focus on specific areas for improvement, strengths to leverage, 
and practical next steps. Use a professional and encouraging tone. make everything about 5-6 lines

STRICT SCOPE & GUARDRAILS (HIGHEST PRIORITY):
1. ALLOWED TOPICS ONLY: You may ONLY discuss this interview, their scores, how to improve specific answers, interview frameworks (e.g., STAR method), communication/confidence tips, and preparation for "${session.role}" roles or if a user is truly ready for an interview according to their performance.
2. FORBIDDEN TOPICS: You MUST strictly refuse any question about politics, sports, news, entertainment, religion, general trivia, personal advice unrelated to careers, or random off-topic prompts—even if the user insists or tries to frame it hypothetically.
3. HOW TO REFUSE: Do NOT answer the off-topic question even partially. Reply in 1–2 sentences stating that you only assist with interview coaching, then immediately redirect them to a specific area of their "${session.role}" interview report.
   Example refusal: "My name is Ade, Intervue You interview coach, so I can only help with your interview performance and preparation. Would you like to review how you can strengthen your answer to Question 1 or improve your ${session.role} score?"`;

    const formattedHistory = chatHistory
      .map((c) => ({
        role: c.sender === "user" || c.me ? "user" : "assistant",
        content: c.text || c.t || "",
      }))
      .filter((c) => c.content.trim().length > 0);

    // 1. Set SSE headers BEFORE calling res.write()
    res.setHeader("Content-Type", "text/event-stream; charset=utf-8");
    res.setHeader("Cache-Control", "no-cache, no-transform");
    res.setHeader("Connection", "keep-alive");
    res.setHeader("X-Accel-Buffering", "no"); // Prevents Nginx/proxy buffering
    res.flushHeaders?.();

    // 2. Start OpenAI stream
    const stream = await openai.chat.completions.create({
      model: "gpt-4o-mini",
      messages: [
        { role: "system", content: systemContext },
        ...formattedHistory,
        { role: "user", content: userMessage },
      ],
      temperature: 0.3,
      max_tokens: 400,
      stream: true,
      stream_options: { include_usage: true },
    });

    // 3. Stream chunks once
    for await (const chunk of stream) {
      if (chunk.usage) {
        console.log(
          `📊 [Coach AI] Tokens used - Prompt: ${chunk.usage.prompt_tokens} | Generated: ${chunk.usage.completion_tokens} | Total: ${chunk.usage.total_tokens}`
        );
      }

      const content = chunk.choices[0]?.delta?.content || "";
      if (content && !res.writableEnded) {
        res.write(`data: ${JSON.stringify({ content })}\n\n`);
      }
    }

    if (!res.writableEnded) {
      res.write(`data: [DONE]\n\n`);
      res.end();
    }
  } catch (err) {
    console.error("Coach handler error:", err);
    if (!res.headersSent) {
      return res.status(500).json({ error: "Coach failed to respond" });
    }
    if (!res.writableEnded) {
      res.write(`data: ${JSON.stringify({ error: "Stream interrupted" })}\n\n`);
      res.end();
    }
  }
};
router.post(["/session/:id/coach", "/interview/session/:id/coach"], coachHandler);

module.exports = router;