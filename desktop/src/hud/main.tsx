import React from "react";
import { createRoot } from "react-dom/client";
import { HudApp } from "./HudApp";
import "./styles.css";

createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <HudApp />
  </React.StrictMode>,
);
