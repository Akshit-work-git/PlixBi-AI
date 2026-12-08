from pathlib import Path


HTML = (Path(__file__).parents[1] / "serve" / "static" / "index.html").read_text(
    encoding="utf-8"
)


def test_overlay_positioning_is_not_overridden():
    assert "body>.site-head,body>main,body>.foot,body>.legal-modal,body>.toast" not in HTML
    assert ".toast{position:fixed" in HTML


def test_guided_workspaces_route_to_specialists_and_depth():
    for mode in ("learn", "build", "decide", "create"):
        assert f'data-mode="{mode}"' in HTML
        assert f"{mode}:{{profile:" in HTML
    for depth in ("quick", "low", "medium", "high", "xhigh"):
        assert f'data-guided-effort="{depth}"' in HTML
    assert "openGuidedMode(b.dataset.mode)" in HTML


def test_real_questions_do_not_use_fixed_answer_shortcuts():
    assert "function simpleCodeAnswer" not in HTML
    assert "function capabilityAnswer" not in HTML
    assert "function casualAnswer" not in HTML
    assert "FAST_FACTS" not in HTML
    assert "currentDateTimeAnswer" not in HTML
    assert "const simpleCode=" not in HTML
    assert "const capability=" not in HTML


def test_capabilities_no_longer_use_sticky_stack():
    assert ".cap-card,.cap-card:nth-child(2),.cap-card:nth-child(3){position:relative" in HTML
    assert ".cap-name{font-size:clamp(52px,8vw,128px)" in HTML
    assert 'class="cap-card cap-reason"' in HTML
    assert 'class="cap-card cap-build"' in HTML
    assert 'class="cap-card cap-create"' in HTML
    assert "decision-map" in HTML
    assert "build-window" in HTML
    assert "create-board" in HTML


def test_hero_is_product_demonstration_not_giant_planet():
    assert '<div class="hero-main"><div class="orbital">' not in HTML
    assert 'class="hero-console"' in HTML
    assert "YOUR DATA / YOUR MACHINE" not in HTML


def test_hero_uses_dot_matrix_hands_without_changing_the_product():
    assert '<canvas id="kindredHands"' in HTML
    assert "function initDotMatrixHands" in HTML
    assert "sheet.crossOrigin='anonymous'" in HTML
    assert "images.higgs.ai" in HTML
    assert "window.__render=render" in HTML
    assert "PlixBi is a local-first AI workspace" in HTML
    assert "height:clamp(600px,calc(100svh - 230px),700px)" in HTML


def test_plixbi_brand_and_voice_input_are_complete():
    assert "Vaelix" not in HTML
    assert "PlixBi" not in HTML
    assert "PlixBi Intelligence" in HTML
    assert 'id="micButton"' in HTML
    assert "async function toggleVoiceInput" in HTML
    assert "window.SpeechRecognition||window.webkitSpeechRecognition" in HTML
    assert "navigator.mediaDevices?.getUserMedia" in HTML
    assert "window.isSecureContext" in HTML
    assert "micButton.onclick=toggleVoiceInput" in HTML


def test_answers_are_structured_and_instruction_leaks_are_repaired():
    assert "function renderTextSegment" in HTML
    assert "rich-list" in HTML
    assert "function hasInstructionLeakage" in HTML
    assert "I(?:'m| am) PlixBi" in HTML
    assert "hasInstructionLeakage(raw)||isGenericNonAnswer(raw,prompt)" in HTML
    assert "function structureKnowledgeAnswer" in HTML
    assert "function isGenericNonAnswer" in HTML
    assert "isGenericNonAnswer(raw,prompt)" in HTML
    assert "Output the actual answer or deliverable" in HTML


def test_failed_live_lookup_does_not_block_the_answer_engine():
    live_gate = HTML.split("if(prompt&&!attachments.length&&shouldUseLiveSources", 1)[1].split("if(!backendReady)", 1)[0]
    assert "unverifiedFactAnswer(prompt)" not in live_gate
    assert "if(researched){answerWithoutModel(prompt,researched,'sourced');return}" in live_gate


def test_instant_replies_are_strict_varied_and_honestly_labelled():
    assert "function instantIntent" in HTML
    assert "words.length>5" in HTML
    assert "const INSTANT_REPLIES" in HTML
    for language in ("english", "hindi", "punjabi", "hinglish"):
        assert f"{language}:{{greeting:" in HTML
    assert "label:'Instant reply'" in HTML
    assert "label:'Local model'" in HTML
    assert "label:'Sourced'" in HTML
    assert "label:'Template'" in HTML
    assert "Generated answer" not in HTML


def test_cloud_boost_is_configured_and_opt_in():
    assert 'src="plixbi-config.js"' in HTML
    assert "cloudBoost:false" in HTML
    assert 'id="cloudBoostToggle" disabled' in HTML
    assert 'id="cloudBadge"' in HTML
    assert "if(settings.cloudBoost&&(serverAvailable||await probeCloudAvailability()))" in HTML
    assert "Cloud boost is off. Local AI is active." in HTML


def test_workflow_cards_are_real_controls():
    for action in ("open", "load", "start"):
        assert f'data-workflow-action="{action}"' in HTML
    assert "if(action==='open')openChat(false)" in HTML
    assert "else if(action==='load')openChat(true)" in HTML
    assert "setComposerPrompt('Help me make progress on: ')" in HTML
    assert 'href="#"' not in HTML


def test_pdf_creation_is_a_direct_product_flow():
    assert "function isPdfCreationRequest" in HTML
    assert "async function fulfillPdfRequest" in HTML
    assert "PDF downloaded successfully" in HTML
    assert "await fulfillPdfRequest(prompt)" in HTML


def test_desktop_sidebar_can_close_and_reopen():
    assert "function setSidebar(collapsed)" in HTML
    assert "chat-app.side-collapsed" in HTML
    assert "$('#collapseSide').onclick=()=>setSidebar(true)" in HTML
    assert "$('#openSide').onclick=()=>setSidebar(false)" in HTML


def test_product_policy_and_performance_contracts():
    assert "freeDailyMessages:100" in HTML
    assert "Qwen2.5-0.5B-Instruct-q4f16_1-MLC" in HTML
    assert "plixbi.model.cached.qwen25-05b.v1" in HTML
    assert "SmolLM2-360M-Instruct-q4f16_1-MLC" in HTML
    assert "enginePreference=(localStorage.getItem(ENGINE_PREF_KEY)||localStorage.getItem(LEGACY_ENGINE_PREF_KEY))==='enhanced'?'enhanced':'stable'" in HTML
    assert "distanceToSegment" not in HTML
    assert "cinemaIdle" not in HTML
    assert "addEventListener('pointermove'" not in HTML
    assert ".plixbi-atmo canvas" in HTML and "display:none!important" in HTML
    assert ".plixbi-atmo:before" in HTML
    assert ".plixbi-atmo:after" in HTML
    assert ".chat-main:after" in HTML


def test_final_ui_system_prevents_popover_and_responsive_failures():
    assert 'id="plixbi-ui-system"' in HTML
    assert 'id="modelScrim"' in HTML
    assert "function setModelMenu(open)" in HTML
    assert "chatApp.classList.toggle('model-menu-open',open)" in HTML
    assert ".model-menu{display:block!important;z-index:140" in HTML
    assert "background:linear-gradient(155deg,#181c2c" in HTML
    assert ".chat-app{--popover-bg:#111522;--popover-edge:rgba(157,141,255,.27);grid-template-rows:minmax(0,1fr)}" in HTML
    assert ".chat-side{grid-column:1;grid-row:1}.chat-main{grid-column:2;grid-row:1" in HTML
    assert ".composer-wrap{position:absolute!important;z-index:20!important}" in HTML
    assert ".chat-side{position:absolute!important;z-index:170" in HTML
    assert "@media(max-width:700px){.model-wrap{position:static}.model-menu{position:fixed" in HTML
    assert 'id="scrollProgress"' in HTML
    assert "function updatePageMotion()" in HTML
    assert "@keyframes workspaceCardIn" in HTML
    assert "@keyframes panelIn" in HTML


def test_living_portrait_replaces_the_old_core_and_offers_both_avatars():
    controller = (Path(__file__).parents[1] / "serve" / "static" / "avatar-control.js").read_text(encoding="utf-8")
    assert 'id="plixbi-living-portrait"' in HTML
    assert 'id="magnetWrap"' in HTML
    assert 'id="faceGl"' in HTML
    assert "const engineFile = 'portrait-engine.js'" in controller
    assert "const engineLoads = new Map()" in controller
    assert "const engineScripts = new Map()" in controller
    assert 'data-avatar-engine-file="${file}"' in controller
    assert "male-portrait-engine.js" not in controller
    assert "setAvatar(localStorage.getItem(key) || 'female')" in controller
    assert 'src="avatar-control.js"' in HTML
    assert 'data-avatar-choice="female"' in HTML
    assert 'data-avatar-choice="male"' in HTML
    assert 'assets/plixbi-female.png' in HTML
    assert 'assets/plixbi-male.png' in HTML
    assert 'id="livingCoreCanvas"' not in HTML
    assert "function initLivingCore()" not in HTML


def test_both_avatars_can_speak_and_the_male_is_interactive():
    controller = (Path(__file__).parents[1] / "serve" / "static" / "avatar-control.js").read_text(encoding="utf-8")
    portrait = (Path(__file__).parents[1] / "serve" / "static" / "portrait-engine.js").read_text(encoding="utf-8")
    male_path = Path(__file__).parents[1] / "serve" / "static" / "male-portrait-engine.js"
    assert not male_path.exists()
    assert 'id="maleAvatarCanvas"' in HTML
    assert 'id="speechOutputToggle"' in HTML
    assert 'speechOutput:false' in HTML
    assert "function speakAnswer" in HTML
    assert "SpeechSynthesisUtterance" in HTML
    assert "🔊 Speak" in HTML
    assert "plixbi-avatar-speech" in HTML
    assert "\\b(?:male|david|mark|guy|ravi|hemant|madhur|prabhat)\\b" in HTML
    assert "!female.test(voice.name)" in HTML
    for method in ("init", "setState", "setTrust", "destroy"):
        assert method in portrait
    assert "PlixBiAvatarEngines.female = window.PlixBiAvatarEngines.male" in portrait
    assert "Shared portrait engine did not register both avatar interfaces" in controller


def test_portrait_performance_budget_is_bounded():
    portrait = (Path(__file__).parents[1] / "serve" / "static" / "portrait-engine.js").read_text(encoding="utf-8")
    assert "dataset.visualQuality === 'lite'" in portrait
    assert "? 30 :" in portrait
    assert "requestIdleCallback" in portrait
    assert "document.hidden" in portrait
    assert "document.body.classList.contains('chat-open')" in portrait
    assert "Math.min(devicePixelRatio || 1, lite ? 1 : 1.5)" in portrait
    assert "FEMALE_BASE + name + '.webp'" in portrait
    assert "url(IDS[name])" in portrait


def test_trust_meter_visual_quality_and_gpu_pause_contracts():
    assert 'id="trustMeter"' in HTML
    assert 'id="trustLabel"' in HTML
    assert 'id="visualQualityOptions"' in HTML
    assert "visualQuality:'full'" in HTML
    assert "function setTrustState" in HTML
    assert "function confidenceFor" in HTML
    assert "function pulseBrainUsage" in HTML
    assert "document.body.classList.add('no-scroll','chat-open')" in HTML
    assert "document.body.classList.contains('chat-open')" in HTML
    assert "Math.min(document.body.dataset.visualQuality==='lite'?1:1.5" in HTML


