import { bindEvaluateEvents, renderEvaluate } from "../pages/evaluate";
import { mountPage } from "../shell";

mountPage("evaluate", "Evaluate", renderEvaluate, bindEvaluateEvents);
