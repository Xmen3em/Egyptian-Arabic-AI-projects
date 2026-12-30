// Every text goes in with textContent, so a ticket can never add HTML to the page.

const TEAMS = {
  BILLING: ["الحسابات", "Billing"],
  DELIVERY: ["التوصيل", "Delivery"],
  RETURNS: ["المرتجعات", "Returns"],
  PRODUCT: ["المنتجات", "Product"],
  OTHER: ["أخرى", "Other"],
};
const URGENCIES = { LOW: ["منخفض", "Low"], NORMAL: ["عادي", "Normal"], HIGH: ["عالي", "High"] };
const PAYMENTS = { card: ["كارت", "Card"], cash_on_delivery: ["كاش عند الاستلام", "Cash on delivery"] };
const STATES = {
  preparing: ["بيتجهز", "Preparing"],
  on_the_way: ["في الطريق", "On the way"],
  delivered: ["وصل", "Delivered"],
  returned: ["المنتج رجع للمتجر", "Item returned"],
  refunded: ["المبلغ اترد", "Refunded"],
};
const NOT_DELIVERED = ["لسه ما وصلش", "Not yet"];
const NEVER_DELIVERED = ["ما وصلش", "Not delivered"];
const NO_AGREED_DATE = ["مفيش", "None"];
const NO_ORDER = "من غير أوردر (No order)";
const DO_THIS_NOW = { text: "المطلوب دلوقتي", english: "Do this now" };

const SERVER_DOWN = "البرنامج مش شغال على الكمبيوتر ده. محتاج يتشغل من جديد، وبعدها تتفتح الصفحة تاني.";
const TICKET_REFUSED = "الرسالة فاضية أو فيها رموز مش مقروءة. محتاجة تتنسخ من جديد.";

// Arabic words with Western digits, as in the replies.
const money = new Intl.NumberFormat("ar-EG-u-nu-latn");
const calendar = new Intl.DateTimeFormat("ar-EG-u-nu-latn", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });

const byId = (id) => document.getElementById(id);
// The no-break space keeps an amount on one line next to a long item name.
const pounds = (amount) => `${money.format(amount)}\u00a0جنيه`;
const inWords = (isoDate) => calendar.format(new Date(isoDate));
const limitInWords = ({ name, last_day: lastDay, passed }) =>
  passed ? `مدة ${name} خلصت. آخر يوم كان ${inWords(lastDay)}.` : `مدة ${name} لحد ${inWords(lastDay)}.`;

const form = byId("ticket-form");
const ticket = byId("ticket");
const orderNumber = byId("order-number");
const button = form.querySelector("button");
const reportDanger = byId("report-danger");

let orders = new Map();
let latestQuestion = 0;

function english(text) {
  const small = document.createElement("small");
  small.lang = "en";
  small.dir = "ltr";
  small.textContent = text;
  return small;
}

function setBilingual(id, [arabic, translation]) {
  byId(id).replaceChildren(arabic, " ", english(translation));
}

function fillList(id, children) {
  byId(id).replaceChildren(...children.map((content) => {
    const item = document.createElement("li");
    item.append(...content);
    return item;
  }));
}

function setDate(id, isoDate, whenMissing) {
  if (isoDate) byId(id).textContent = inWords(isoDate);
  else setBilingual(id, whenMissing);
}

function orderOption(order) {
  // An option cannot hold <bdi>, so invisible isolation marks keep a Latin item name in place.
  const items = order.items.map((item) => `\u2068${item.name}\u2069`).join(" و");
  return new Option(`${order.number}: ${items}`, order.number);
}

function showOrder(order) {
  byId("order").hidden = !order;
  if (!order) return;
  byId("order-heading").textContent = order.number;
  fillList("order-items", order.items.map((item) => {
    const name = document.createElement("bdi");
    name.append(item.name, " ", english(item.english));
    return [name, pounds(item.price_egp)];
  }));
  byId("order-total").textContent = pounds(order.total_egp);
  setBilingual("order-payment", PAYMENTS[order.payment]);
  byId("order-paid-twice").hidden = !order.paid_twice;
  setBilingual("order-state", STATES[order.state]);
  setDate("order-ordered", order.ordered_on);
  setDate("order-agreed", order.agreed_on, NO_AGREED_DATE);
  setDate("order-delivered", order.delivered_on, order.refunded_on ? NEVER_DELIVERED : NOT_DELIVERED);
  byId("order-return").hidden = !order.returned_on;
  if (order.returned_on) setDate("order-returned", order.returned_on);
  byId("order-refund").hidden = !order.refunded_on;
  if (order.refunded_on) setDate("order-refunded", order.refunded_on);
}

function paragraph(text, className) {
  const line = document.createElement("p");
  line.className = className;
  line.textContent = text;
  return line;
}

function englishParagraph(text) {
  const line = paragraph(text, "english");
  line.lang = "en";
  line.dir = "ltr";
  return line;
}

function policyWithLimits(policy, limits) {
  const id = document.createElement("strong");
  id.dir = "ltr";
  id.textContent = policy.id;
  return [id, paragraph(policy.text, ""), ...limits, englishParagraph(policy.english)];
}

function possiblePolicy(policy) {
  return policyWithLimits(policy, policy.time_limits.map((limit) => paragraph(limitInWords(limit), "limit")));
}

function timeUsed(limit) {
  const bar = document.createElement("progress");
  bar.max = limit.days;
  bar.value = limit.days_used;
  bar.ariaHidden = "true"; // the sentence above it says the same
  return [paragraph(`${limitInWords(limit)} الأيام اللي فاتت: ${limit.days_used} من ${limit.days}.`, "limit"), bar];
}

function citedPolicy(policy) {
  // A limit that has passed is already stated above the policies.
  const open = policy.time_limits.filter((limit) => !limit.passed);
  return [...policyWithLimits(policy, open.flatMap(timeUsed)), englishParagraph(`Source: ${policy.source.reference}`)];
}

function showCitedPolicies({ cited_policies: policies, missing_information: missing }) {
  byId("policy").hidden = policies.length === 0;
  byId("ask-first").hidden = policies.length > 0 || missing.length === 0;
  byId("no-policy").hidden = policies.length > 0 || missing.length > 0;
  fillList("cited-policies", policies.map(citedPolicy));
}

function showPossiblePolicies(policies) {
  byId("possible").hidden = false;
  fillList("possible-policies", policies.map(possiblePolicy));
  const passed = policies.flatMap((policy) => policy.time_limits).filter((limit) => limit.passed);
  byId("passed").hidden = passed.length === 0;
  // Two policies can share a time limit, and it is stated once.
  const byName = new Map(passed.map((limit) => [limit.name, limit]));
  fillList("passed-limits", [...byName.values()].map((limit) => [limitInWords(limit), " ", english(limit.english)]));
}

const bilingualLine = ({ text, english: translation }) => [text, " ", english(translation)];

function bulletList(tag, texts) {
  const list = document.createElement(tag);
  list.append(...texts.map((text) => {
    const item = document.createElement("li");
    item.append(...bilingualLine(text));
    return item;
  }));
  return list;
}

function strongWarning({ title, english: translation, reasons }, steps) {
  const section = document.createElement("section");
  section.className = "sheet strong-warning";
  const heading = document.createElement("h2");
  heading.tabIndex = -1;
  const sign = document.createElement("span");
  sign.ariaHidden = "true"; // the title says the same
  sign.textContent = "\u26a0\ufe0e ";
  heading.append(sign, ...bilingualLine({ text: title, english: translation }));
  section.append(heading, bulletList("ul", reasons));
  if (steps.length > 0) {
    const stepsTitle = document.createElement("h3");
    stepsTitle.append(...bilingualLine(DO_THIS_NOW));
    section.append(stepsTitle, bulletList("ol", steps));
  }
  return section;
}

// One short paragraph, because about half of all tickets get this note.
function quietNote({ title, english: translation, reasons }) {
  return bilingualLine({
    text: [`${title}.`, ...reasons.map((reason) => reason.text)].join(" "),
    english: [`${translation}.`, ...reasons.map((reason) => reason.english)].join(" "),
  });
}

function showWarnings({ warnings, what_to_do_now: steps }) {
  const quiet = warnings.find((warning) => warning.kind === "uncertain");
  byId("warnings").replaceChildren(...warnings.filter((warning) => warning !== quiet)
    .map((warning) => strongWarning(warning, warning.kind === "danger" ? steps : [])));
  byId("uncertain").hidden = !quiet;
  byId("uncertain").replaceChildren(...(quiet ? quietNote(quiet) : []));
  const danger = warnings.some((warning) => warning.kind === "danger");
  reportDanger.hidden = danger;
  if (!danger) return;
  // On a phone the warning would be below the order, so danger takes the support agent there.
  const first = byId("warnings").firstElementChild;
  first.querySelector("h2").focus();
  first.scrollIntoView({ block: "nearest" });
}

function showAnswer(answer) {
  byId("empty").hidden = true;
  byId("draft").hidden = false;
  setBilingual("team", TEAMS[answer.team]);
  setBilingual("urgency", URGENCIES[answer.urgency]);
  byId("urgency").classList.toggle("high", answer.urgency === "HIGH");
  byId("summary").textContent = answer.summary;
  byId("reply").textContent = answer.reply;
  byId("missing").hidden = answer.missing_information.length === 0;
  fillList("missing-items", answer.missing_information.map((item) => [item]));
  showCitedPolicies(answer);
  showPossiblePolicies(answer.possible_policies);
  showWarnings(answer); // last, because it can move the focus
}

// A draft belongs to one ticket and one order, so changing either removes it.
function clearAnswer() {
  latestQuestion += 1;
  byId("empty").hidden = false;
  for (const id of ["draft", "passed", "policy", "ask-first", "no-policy", "possible"]) byId(id).hidden = true;
  byId("warnings").replaceChildren();
  byId("error").textContent = "";
}

function showLength() {
  byId("ticket-length").textContent = `${ticket.value.length} من ${ticket.maxLength} حرف`;
}

// danger is true when the support agent says that there is danger. Every new question starts without it.
async function askForDraft(danger) {
  clearAnswer();
  const question = latestQuestion;
  button.disabled = true;
  try {
    const response = await fetch("/api/assist", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: ticket.value, order_number: orderNumber.value || null, danger }),
    });
    const answer = await response.json();
    if (question !== latestQuestion) return;
    if (response.ok) showAnswer(answer);
    else byId("error").textContent = TICKET_REFUSED;
  } catch {
    if (question === latestQuestion) byId("error").textContent = SERVER_DOWN;
  } finally {
    button.disabled = false;
  }
}

async function start() {
  let store;
  try {
    store = await (await fetch("/api/store")).json();
  } catch {
    byId("error").textContent = SERVER_DOWN;
    return;
  }
  orders = new Map(store.orders.map((order) => [order.number, order]));
  // No order comes first, so a forgotten choice asks for the number and never uses the wrong order.
  orderNumber.replaceChildren(new Option(NO_ORDER, ""), ...store.orders.map(orderOption));
  ticket.maxLength = store.max_ticket_characters;
  showLength();
}

form.addEventListener("submit", (event) => { event.preventDefault(); askForDraft(false); });
reportDanger.addEventListener("click", () => askForDraft(true));
ticket.addEventListener("input", () => { clearAnswer(); showLength(); });
orderNumber.addEventListener("change", () => { clearAnswer(); showOrder(orders.get(orderNumber.value)); });
start();
