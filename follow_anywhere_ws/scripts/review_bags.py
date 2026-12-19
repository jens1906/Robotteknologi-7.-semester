import bisect
import json
import math
import os
import sys
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse

import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

from perception.evaluation_metrics import (ANSWER_UNANSWERED, EVALUATION_SETTING_DEFAULTS, FOLLOWING_STATE,
                                           LEADER_VISIBLE_STATUS, ConvertStampToSeconds, RunMetrics)
from perception.evaluation_report import FormatReportJson, FormatReportMarkdown
from perception.system_usage import WATCHED_NODES, NodeUsage, SystemSample

# Server
SERVER_ADDRESS = '127.0.0.1'
SERVER_PORT = 8800
PAGE_FILE = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'review_bags.html')

# Files in a bag folder
METADATA_FILE = 'metadata.yaml'
LIVE_REPORT_FILE = 'evaluation_report.json'
NAVIGATION_REPORT_FILE = 'evaluation_report_navigation.json'
REVIEW_FILE = 'review.json'
REVIEWED_REPORT_JSON_FILE = 'evaluation_report_reviewed.json'
REVIEWED_REPORT_MARKDOWN_FILE = 'evaluation_report_reviewed.md'

# Log lines that open and close the windows
NAVIGATION_START_TEXT = 'navigation started'
NAVIGATION_STOP_TEXT = 'navigation stopped'
RUN_START_TEXT = 'EvaluationNode: run started'
RUN_FINISH_TEXT = 'EvaluationNode: run finished'
WEB_VIEWER_NODE = 'web_viewer'
EVALUATION_NODE = 'evaluation_node'

# Timeline
SPEED_SAMPLE_PERIOD = 0.05
TIME_DECIMALS = 3
MANUAL_MARK_TOPIC = 'manual_mark'

# Review answers
ANSWER_VALUES = {'yes': 1, 'no': 0}
JUDGED_EVENT_TYPES = ('loss', 'near_collision', 'suspected_switch')

# Perception test bags
PERCEPTION_TEST_FOLDER = 'Perception_Module_Test'
LEADER_LOCK_EVENT = 'lock'
ENROLLING_STATE = 1
VIEW_GROUP_FIELDS = ('front_views', 'back_views', 'side_left_views', 'side_right_views', 'partly_hidden_views')


@dataclass
class BagMessage:
    time: float
    topic: str
    message: object


@dataclass
class CameraFrame:
    time: float
    stampNanoseconds: int
    jpeg: bytes


@dataclass
class BagRecording:
    folder: str
    startNanoseconds: int
    durationSeconds: float
    runSettings: SimpleNamespace
    cameraFrames: list = field(default_factory=list)
    metricMessages: list = field(default_factory=list)
    timeline: dict = field(default_factory=dict)


def FindBagFolders(rootFolder):
    bagFolders = []
    for folderPath, folderNames, fileNames in os.walk(rootFolder):
        folderNames.sort()
        if METADATA_FILE in fileNames:
            bagFolders.append(os.path.relpath(folderPath, rootFolder))
            folderNames.clear()
    return bagFolders


def ReadJsonFile(filePath):
    if not os.path.exists(filePath):
        return None
    with open(filePath) as jsonFile:
        return json.load(jsonFile)


def WriteTextFile(filePath, text):
    with open(filePath, 'w') as textFile:
        textFile.write(text)


def ReadRunSettings(bagFolder):
    liveReport = ReadJsonFile(os.path.join(bagFolder, LIVE_REPORT_FILE)) or {}
    return SimpleNamespace(**{**EVALUATION_SETTING_DEFAULTS, **liveReport.get('parameters', {})})


def LoadBag(bagFolder):
    metadata = rosbag2_py.Info().read_metadata(bagFolder, 'mcap')
    recording = BagRecording(folder=bagFolder, startNanoseconds=metadata.starting_time.nanoseconds,
                             durationSeconds=metadata.duration.nanoseconds * 1e-9,
                             runSettings=ReadRunSettings(bagFolder))
    timeline = {
        'duration': recording.durationSeconds,
        'leaderStates': [],
        'leaderDistance': [],
        'leaderPoints': [],
        'clearance': [],
        'obstacles': [],
        'speed': [],
        'navigationCommands': [],
        'textLines': [],
        'overlays': {},
    }
    windowTimes = {}
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=bagFolder, storage_id='mcap'), rosbag2_py.ConverterOptions('', ''))
    messageTypes = {topic.name: topic.type for topic in reader.get_all_topics_and_types()}
    readTopics = ['/camera/camera/color/image_raw/compressed', '/perception/debug_frame', '/perception/leader',
                  '/perception/camera/leader', '/perception/obstacles_combined', '/api/sport/request',
                  '/evaluation/system_usage', '/sportmodestate', '/rosout', '/perception/debug', '/evaluation/debug',
                  '/web_viewer/debug']
    reader.set_filter(rosbag2_py.StorageFilter(topics=[topic for topic in readTopics if topic in messageTypes]))
    messageClasses = {}
    while reader.has_next():
        topic, data, receiveNanoseconds = reader.read_next()
        if topic not in messageClasses:
            messageClasses[topic] = get_message(messageTypes[topic])
        message = deserialize_message(data, messageClasses[topic])
        bagTime = (receiveNanoseconds - recording.startNanoseconds) * 1e-9
        AddBagMessage(recording, timeline, windowTimes, BagMessage(bagTime, topic, message))
    AddManualMarks(recording, windowTimes)
    recording.metricMessages.sort(key=lambda bagMessage: bagMessage.time)
    timeline['frameTimes'] = [CleanNumber(cameraFrame.time) for cameraFrame in recording.cameraFrames]
    timeline['frameOverlays'] = [timeline['overlays'].get(cameraFrame.stampNanoseconds)
                                 for cameraFrame in recording.cameraFrames]
    del timeline['overlays']
    timeline['isPerceptionTest'] = IsPerceptionTest(bagFolder)
    timeline['leaderLocks'] = [[CleanNumber(leaderLock[0]), CleanNumber(leaderLock[1]), leaderLock[2]]
                               for leaderLock in BuildLeaderLocks(FindDebugFrames(recording))]
    timeline['windows'] = BuildWindows(recording, windowTimes, timeline)
    recording.timeline = timeline
    return recording


def AddBagMessage(recording, timeline, windowTimes, bagMessage):
    message = bagMessage.message
    bagTime = CleanNumber(bagMessage.time)
    if bagMessage.topic == '/camera/camera/color/image_raw/compressed':
        recording.cameraFrames.append(CameraFrame(bagMessage.time, ConvertStampToNanoseconds(message.header.stamp),
                                                  bytes(message.data)))
    elif bagMessage.topic == '/perception/debug_frame':
        recording.metricMessages.append(bagMessage)
        timeline['overlays'][ConvertStampToNanoseconds(message.header.stamp)] = BuildOverlay(message)
        if not timeline['leaderStates'] or timeline['leaderStates'][-1][1] != message.leader_state:
            timeline['leaderStates'].append([bagTime, message.leader_state])
    elif bagMessage.topic == '/perception/leader':
        recording.metricMessages.append(bagMessage)
        leaderDistance = math.hypot(message.closest_point.x, message.closest_point.y)
        if message.status == LEADER_VISIBLE_STATUS and math.isfinite(leaderDistance):
            timeline['leaderDistance'].append([bagTime, round(leaderDistance, TIME_DECIMALS)])
        leaderPoint = message.closest_point if message.status == LEADER_VISIBLE_STATUS else message.last_known_point
        timeline['leaderPoints'].append([bagTime, CleanNumber(leaderPoint.x), CleanNumber(leaderPoint.y),
                                         message.status == LEADER_VISIBLE_STATUS])
    elif bagMessage.topic == '/perception/camera/leader':
        recording.metricMessages.append(bagMessage)
    elif bagMessage.topic == '/perception/obstacles_combined':
        recording.metricMessages.append(bagMessage)
        obstacleDistances = [math.hypot(obstacle.closest_point.x, obstacle.closest_point.y)
                             for obstacle in message.obstacles]
        clearance = min((distance for distance in obstacleDistances if math.isfinite(distance)), default=math.nan)
        if math.isfinite(clearance):
            timeline['clearance'].append([bagTime, round(clearance, TIME_DECIMALS)])
        timeline['obstacles'].append([bagTime, [[CleanNumber(obstacle.closest_point.x),
                                                 CleanNumber(obstacle.closest_point.y), obstacle.is_person]
                                                for obstacle in message.obstacles]])
    elif bagMessage.topic == '/api/sport/request':
        recording.metricMessages.append(bagMessage)
        timeline['navigationCommands'].append(bagTime)
    elif bagMessage.topic == '/evaluation/system_usage':
        recording.metricMessages.append(bagMessage)
    elif bagMessage.topic == '/sportmodestate':
        if not timeline['speed'] or bagTime - timeline['speed'][-1][0] >= SPEED_SAMPLE_PERIOD:
            timeline['speed'].append([bagTime, round(math.hypot(message.velocity[0], message.velocity[1]), 3)])
    elif bagMessage.topic == '/rosout':
        timeline['textLines'].append([bagTime, f'rosout {message.name}', message.msg])
        RememberWindowTime(windowTimes, bagMessage.time, message.name, message.msg)
    else:
        timeline['textLines'].append([bagTime, bagMessage.topic, message.data])


def RememberWindowTime(windowTimes, bagTime, nodeName, logText):
    if nodeName == WEB_VIEWER_NODE and logText == NAVIGATION_START_TEXT:
        windowTimes.setdefault('navigationStart', bagTime)
    if nodeName == WEB_VIEWER_NODE and logText == NAVIGATION_STOP_TEXT:
        windowTimes['navigationStop'] = bagTime
    if nodeName == EVALUATION_NODE and logText == RUN_START_TEXT:
        windowTimes['runStart'] = bagTime
    if nodeName == EVALUATION_NODE and logText.startswith(RUN_FINISH_TEXT):
        windowTimes['runFinish'] = bagTime


def BuildOverlay(debugFrame):
    return {
        'state': debugFrame.leader_state,
        'trackId': debugFrame.leader_track_id,
        'secondsSinceSeen': CleanNumber(debugFrame.seconds_since_seen),
        'distance': CleanNumber(debugFrame.leader_distance),
        'people': [[round(person.x_min), round(person.y_min), round(person.x_max), round(person.y_max), person.id,
                    person.is_leader, CleanNumber(person.reid_distance)] for person in debugFrame.people],
    }


def AddManualMarks(recording, windowTimes):
    liveReport = ReadJsonFile(os.path.join(recording.folder, LIVE_REPORT_FILE)) or {}
    runStart = windowTimes.get('runStart', 0.0)
    stampedMessages = [bagMessage for bagMessage in recording.metricMessages
                       if bagMessage.topic in ('/perception/leader', '/perception/debug_frame')
                       and bagMessage.time >= runStart]
    if not stampedMessages:
        return
    runStartStamp = ConvertStampToSeconds(stampedMessages[0].message.header.stamp)
    for event in liveReport.get('events', []):
        if event['eventType'] in ('collision', 'wrong_leader'):
            markTime = FindLiveRunTime(stampedMessages, runStartStamp, event['runTime'])
            recording.metricMessages.append(BagMessage(markTime, MANUAL_MARK_TOPIC, SimpleNamespace(
                eventType=event['eventType'], note=event['description'])))


def FindLiveRunTime(stampedMessages, runStartStamp, liveRunTime):
    markTime = stampedMessages[0].time
    latestRunTime = -math.inf
    for bagMessage in stampedMessages:
        latestRunTime = max(latestRunTime, ConvertStampToSeconds(bagMessage.message.header.stamp) - runStartStamp)
        if round(latestRunTime, TIME_DECIMALS) > liveRunTime:
            break
        markTime = bagMessage.time
    return markTime


def BuildWindows(recording, windowTimes, timeline):
    navigationStart = windowTimes.get('navigationStart')
    navigationStop = windowTimes.get('navigationStop', recording.durationSeconds)
    if navigationStart is None and timeline['isPerceptionTest']:
        enrollingTimes = [stateTime for stateTime, leaderState in timeline['leaderStates']
                          if leaderState == ENROLLING_STATE]
        followingStart = next((stateTime for stateTime, leaderState in timeline['leaderStates']
                               if leaderState == FOLLOWING_STATE and stateTime > max(enrollingTimes, default=-1.0)), 0.0)
        return {
            'recording': [0.0, recording.durationSeconds],
            'liveRun': [windowTimes.get('runStart', 0.0), windowTimes.get('runFinish', recording.durationSeconds)],
            'navigation': None,
            'default': [followingStart, recording.durationSeconds],
            'defaultSource': 'first FOLLOWING after the last enrolment to end of recording (perception test)',
        }
    return {
        'recording': [0.0, recording.durationSeconds],
        'liveRun': [windowTimes.get('runStart', 0.0), windowTimes.get('runFinish', recording.durationSeconds)],
        'navigation': [navigationStart, navigationStop] if navigationStart is not None else None,
        'default': [navigationStart, navigationStop] if navigationStart is not None
        else [0.0, recording.durationSeconds],
        'defaultSource': ('navigation started to ' + ('stopped' if 'navigationStop' in windowTimes
                                                      else 'end of recording (no stop logged)'))
        if navigationStart is not None else 'whole run (navigation never started)',
    }


def ReplayRunMetrics(recording, windowStart, windowEnd):
    runMetrics = RunMetrics(recording.runSettings)
    newestCameraStampSeconds = math.nan
    eventTimes = []
    for bagMessage in recording.metricMessages:
        if bagMessage.time > windowEnd:
            break
        if bagMessage.topic == '/perception/camera/leader':
            newestCameraStampSeconds = ConvertStampToSeconds(bagMessage.message.header.stamp)
            continue
        if bagMessage.time < windowStart:
            continue
        receiveSeconds = recording.startNanoseconds * 1e-9 + bagMessage.time
        FeedRunMetrics(runMetrics, bagMessage, newestCameraStampSeconds, receiveSeconds)
        eventTimes += [bagMessage.time] * (len(runMetrics.events) - len(eventTimes))
    return runMetrics, eventTimes


def FeedRunMetrics(runMetrics, bagMessage, newestCameraStampSeconds, receiveSeconds):
    message = bagMessage.message
    if bagMessage.topic == '/perception/leader':
        stampSeconds = ConvertStampToSeconds(message.header.stamp)
        runMetrics.UpdateLeader(stampSeconds, message.status, message.closest_point, message.last_known_point,
                                receiveSeconds)
        runMetrics.UpdateCameraAgeAtFusion((stampSeconds - newestCameraStampSeconds) * 1000.0)
    elif bagMessage.topic == '/perception/debug_frame':
        runMetrics.UpdateDebugFrame(ConvertStampToSeconds(message.header.stamp), message.leader_state,
                                    message.seconds_since_seen, message.frame_time_ms, message.image_age_ms)
    elif bagMessage.topic == '/perception/obstacles_combined':
        runMetrics.UpdateObstacles([math.hypot(obstacle.closest_point.x, obstacle.closest_point.y)
                                    for obstacle in message.obstacles])
    elif bagMessage.topic == '/api/sport/request':
        runMetrics.CountNavigationCommand(receiveSeconds)
    elif bagMessage.topic == '/evaluation/system_usage':
        runMetrics.UpdateSystemUsage(BuildSystemSample(message))
    elif bagMessage.topic == MANUAL_MARK_TOPIC:
        runMetrics.MarkEvent(message.eventType, message.note)


def BuildSystemSample(usageMessage):
    return SystemSample(
        cpuPercent=usageMessage.cpu_percent,
        cpuCorePercent=list(usageMessage.cpu_core_percent),
        ramUsedMb=usageMessage.ram_used_mb,
        ramTotalMb=usageMessage.ram_total_mb,
        swapUsedMb=usageMessage.swap_used_mb,
        gpuPercent=usageMessage.gpu_percent,
        cpuTemperature=usageMessage.cpu_temperature,
        gpuTemperature=usageMessage.gpu_temperature,
        junctionTemperature=usageMessage.junction_temperature,
        powerTotalMw=usageMessage.power_total_mw,
        diskReadMbps=usageMessage.disk_read_mbps,
        diskWriteMbps=usageMessage.disk_write_mbps,
        diskFreeGb=usageMessage.disk_free_gb,
        networkReceiveMbps=usageMessage.network_receive_mbps,
        networkSendMbps=usageMessage.network_send_mbps,
        loopbackMbps=usageMessage.loopback_mbps,
        nodes={nodeName: NodeUsage(cpuPercent=getattr(usageMessage, f'{nodeName}_cpu_percent'),
                                   memoryMb=getattr(usageMessage, f'{nodeName}_memory_mb'))
               for nodeName in WATCHED_NODES})


def DescribeWindow(recording, windowStart, windowEnd):
    runMetrics, eventTimes = ReplayRunMetrics(recording, windowStart, windowEnd)
    events = [[CleanNumber(eventTime), event.eventType, event.description]
              for eventTime, event in zip(eventTimes, runMetrics.events)]
    return {
        'events': events,
        'runDuration': round(runMetrics.CalculateRunTime(), TIME_DECIMALS),
        'lossCount': runMetrics.lossCount,
        'lossTimeRatio': CleanNumber(runMetrics.CalculateLossTimeRatio()),
        'nearCollisionCount': runMetrics.nearCollisionCount,
        'minimumObstacleClearance': CleanNumber(runMetrics.minimumObstacleClearance),
        'averageDistance': CleanNumber(runMetrics.CalculateDistanceStatistics().averageDistance),
        'leaderInSightAtEnd': runMetrics.leaderState == FOLLOWING_STATE,
    }


def BuildReviewedReport(recording, review):
    windowStart, windowEnd = review['windowStart'], review['windowEnd']
    runMetrics, eventTimes = ReplayRunMetrics(recording, windowStart, windowEnd)
    finishRequest = SimpleNamespace(collision=ConvertAnswer(review.get('collision')),
                                    wrong_leader=ConvertAnswer(review.get('wrongLeader')),
                                    leader_in_sight_at_end=ConvertAnswer(review.get('leaderInSightAtEnd')),
                                    notes=review.get('notes', ''))
    report = runMetrics.BuildReport(finishRequest)
    for event, eventTime in zip(report['events'], eventTimes):
        event['bagTime'] = CleanNumber(eventTime)
    report['review'] = SummariseReview(recording, review, report['events'])
    if IsPerceptionTest(recording.folder):
        report['perceptionTest'] = MeasurePerceptionTest(recording, review)
    return report


def ConvertAnswer(answerText):
    return ANSWER_VALUES.get(answerText, ANSWER_UNANSWERED)


def SummariseReview(recording, review, events):
    verdicts = review.get('eventVerdicts', {})
    judgedCounts = {}
    for event in events:
        if event['eventType'] not in JUDGED_EVENT_TYPES:
            continue
        verdict = verdicts.get(FormatEventKey(event['eventType'], event['bagTime']), {}).get('real')
        countName = {True: 'real', False: 'false'}.get(verdict, 'unjudged')
        typeCounts = judgedCounts.setdefault(event['eventType'], {'real': 0, 'false': 0, 'unjudged': 0})
        typeCounts[countName] += 1
    return {
        'complete': bool(review.get('complete')),
        'window': [review['windowStart'], review['windowEnd']],
        'defaultWindow': recording.timeline['windows']['default'],
        'windowStartOk': review.get('windowStartOk'),
        'windowEndOk': review.get('windowEndOk'),
        'collisionTime': review.get('collisionTime'),
        'collisionNote': review.get('collisionNote', ''),
        'wrongLeaderNote': review.get('wrongLeaderNote', ''),
        'judgedEvents': judgedCounts,
        'leaderInFrameSpans': review.get('leaderInFrameSpans', []),
        'lockVerdicts': review.get('lockVerdicts', {}),
    }


def FormatEventKey(eventType, bagTime):
    return f'{eventType}@{bagTime:.3f}'


def IsPerceptionTest(bagFolder):
    return PERCEPTION_TEST_FOLDER in bagFolder.split(os.sep)


def FindDebugFrames(recording):
    return [bagMessage for bagMessage in recording.metricMessages if bagMessage.topic == '/perception/debug_frame']


def BuildLeaderLocks(debugFrames):
    leaderLocks = []
    for frameIndex, bagMessage in enumerate(debugFrames):
        trackId = bagMessage.message.leader_track_id
        if trackId < 0:
            continue
        frameEnd = debugFrames[frameIndex + 1].time if frameIndex + 1 < len(debugFrames) else bagMessage.time
        if leaderLocks and leaderLocks[-1][2] == trackId:
            leaderLocks[-1][1] = frameEnd
        else:
            leaderLocks.append([bagMessage.time, frameEnd, trackId])
    return leaderLocks


def MeasurePerceptionTest(recording, review):
    windowStart, windowEnd = review['windowStart'], review['windowEnd']
    inFrameSpans = [span for span in review.get('leaderInFrameSpans', []) if span[1] is not None]
    lockVerdicts = review.get('lockVerdicts', {})
    debugFrames = FindDebugFrames(recording)
    lockStarts = [leaderLock[0] for leaderLock in BuildLeaderLocks(debugFrames)]
    inFrameFrames = chosenFrames = 0
    inFrameSeconds = chosenSeconds = wrongSeconds = chosenOutsideSpansSeconds = 0.0
    reidDistances = []
    windowLockKeys = set()
    firstViews = lastViews = None
    addedViews = 0
    for frameIndex, bagMessage in enumerate(debugFrames):
        if not windowStart <= bagMessage.time <= windowEnd:
            continue
        debugFrame = bagMessage.message
        frameDuration = debugFrames[frameIndex + 1].time - bagMessage.time if frameIndex + 1 < len(debugFrames) else 0.0
        views = [getattr(debugFrame, viewField) for viewField in VIEW_GROUP_FIELDS]
        if lastViews is None:
            firstViews = views
        else:
            addedViews += sum(max(viewCount - previousCount, 0) for viewCount, previousCount in zip(views, lastViews))
        lastViews = views
        verdict = None
        if debugFrame.leader_track_id >= 0:
            lockStart = lockStarts[bisect.bisect_right(lockStarts, bagMessage.time) - 1]
            lockKey = FormatEventKey(LEADER_LOCK_EVENT, CleanNumber(lockStart))
            windowLockKeys.add(lockKey)
            verdict = lockVerdicts.get(lockKey)
        isInFrame = any(spanStart <= bagMessage.time <= spanEnd for spanStart, spanEnd in inFrameSpans)
        if isInFrame:
            inFrameFrames += 1
            inFrameSeconds += frameDuration
        if verdict == 'correct' and isInFrame:
            chosenFrames += 1
            chosenSeconds += frameDuration
            reidDistances += [person.reid_distance for person in debugFrame.people
                              if person.is_leader and math.isfinite(person.reid_distance)]
        elif verdict == 'correct':
            chosenOutsideSpansSeconds += frameDuration
        if verdict == 'wrong':
            wrongSeconds += frameDuration
    return {
        'leaderInFrameSeconds': inFrameSeconds,
        'leaderInFrameFrames': inFrameFrames,
        'leaderChosenSeconds': chosenSeconds,
        'leaderChosenFrames': chosenFrames,
        'leaderChosenRatio': chosenFrames / inFrameFrames if inFrameFrames else math.nan,
        'wrongLeaderLocks': sum(lockVerdicts.get(lockKey) == 'wrong' for lockKey in windowLockKeys),
        'wrongLeaderSeconds': wrongSeconds,
        'unjudgedLocks': sum(lockVerdicts.get(lockKey) not in ('correct', 'wrong') for lockKey in windowLockKeys),
        'correctLeaderOutsideSpansSeconds': chosenOutsideSpansSeconds,
        'averageLeaderReidDistance': sum(reidDistances) / len(reidDistances) if reidDistances else math.nan,
        'viewsAtStart': dict(zip(VIEW_GROUP_FIELDS, firstViews or [])),
        'viewsAtEnd': dict(zip(VIEW_GROUP_FIELDS, lastViews or [])),
        'viewsAdded': addedViews,
    }


def FormatReviewedMarkdown(report):
    review = report['review']
    markdown = FormatReportMarkdown(report).replace('# Evaluation report', '# Evaluation report (reviewed)', 1)
    windowLine = (f'Window: {review["window"][0]:.2f} s to {review["window"][1]:.2f} s of the bag '
                  f'(default {review["defaultWindow"][0]:.2f} s to {review["defaultWindow"][1]:.2f} s).')
    markdown = markdown.replace('\n\nRun duration', f'\n\n{windowLine}\n\nRun duration', 1)
    lines = ['## Review', '', f'- Complete: {"yes" if review["complete"] else "no"}',
             f'- Window start ok: {review["windowStartOk"]}, window end ok: {review["windowEndOk"]}',
             f'- Collision time: {review["collisionTime"]}, note: {review["collisionNote"] or "-"}',
             f'- Wrong leader note: {review["wrongLeaderNote"] or "-"}']
    for eventType, typeCounts in review['judgedEvents'].items():
        lines.append(f'- {eventType}: {typeCounts["real"]} real, {typeCounts["false"]} false, '
                     f'{typeCounts["unjudged"]} not judged')
    if 'perceptionTest' in report:
        lines += [''] + FormatPerceptionMarkdown(report['perceptionTest'])
    return markdown + '\n' + '\n'.join(lines) + '\n'


def FormatPerceptionMarkdown(perceptionTest):
    chosenRatio = perceptionTest['leaderChosenRatio']
    reidDistance = perceptionTest['averageLeaderReidDistance']
    viewChanges = ', '.join(f'{viewField.replace("_views", "")} {perceptionTest["viewsAtStart"][viewField]} -> '
                            f'{viewCount}' for viewField, viewCount in perceptionTest['viewsAtEnd'].items())
    return ['## Perception test', '',
            f'- Leader in frame (marked by hand): {perceptionTest["leaderInFrameSeconds"]:.2f} s, '
            f'{perceptionTest["leaderInFrameFrames"]} frames',
            f'- Leader chosen while in frame: {perceptionTest["leaderChosenSeconds"]:.2f} s, '
            f'{perceptionTest["leaderChosenFrames"]} frames = '
            + (f'{chosenRatio * 100:.1f} %' if math.isfinite(chosenRatio) else '-'),
            f'- Wrong leader: {perceptionTest["wrongLeaderLocks"]} locks, {perceptionTest["wrongLeaderSeconds"]:.2f} s',
            f'- Leader locks not judged: {perceptionTest["unjudgedLocks"]}',
            f'- Correct leader chosen outside the marked spans: '
            f'{perceptionTest["correctLeaderOutsideSpansSeconds"]:.2f} s (should be 0)',
            f'- Average ReID distance of the chosen leader: '
            + (f'{reidDistance:.3f}' if math.isfinite(reidDistance) else '-')
            + ' (lower = surer)',
            f'- Views: {viewChanges}; views added: {perceptionTest["viewsAdded"]}']


def SaveReview(recording, review):
    with open(os.path.join(recording.folder, REVIEW_FILE), 'w') as reviewFile:
        json.dump(review, reviewFile, indent=2)
    report = BuildReviewedReport(recording, review)
    WriteTextFile(os.path.join(recording.folder, REVIEWED_REPORT_JSON_FILE), FormatReportJson(report))
    reviewedMarkdown = FormatReviewedMarkdown(report)
    WriteTextFile(os.path.join(recording.folder, REVIEWED_REPORT_MARKDOWN_FILE), reviewedMarkdown)
    return reviewedMarkdown


def ReadReviewStatus(bagFolder):
    review = ReadJsonFile(os.path.join(bagFolder, REVIEW_FILE))
    if review is None:
        return 'todo'
    return 'done' if review.get('complete') else 'incomplete'


def ConvertStampToNanoseconds(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def CleanNumber(value):
    return round(value, TIME_DECIMALS) if math.isfinite(value) else None


class ReviewServer(ThreadingHTTPServer):
    def __init__(self, rootFolder):
        super().__init__((SERVER_ADDRESS, SERVER_PORT), ReviewRequestHandler)
        self.rootFolder = rootFolder
        self.bagNames = FindBagFolders(rootFolder)
        self.loadedRecording = None

    def GetRecording(self, bagName):
        bagFolder = os.path.join(self.rootFolder, bagName)
        if self.loadedRecording is None or self.loadedRecording.folder != bagFolder:
            self.loadedRecording = LoadBag(bagFolder)
        return self.loadedRecording


class ReviewRequestHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        requestUrl = urlparse(self.path)
        query = {name: values[0] for name, values in parse_qs(requestUrl.query).items()}
        if requestUrl.path == '/':
            with open(PAGE_FILE, 'rb') as pageFile:
                self.SendBytes(pageFile.read(), 'text/html; charset=utf-8')
        elif requestUrl.path == '/api/bags':
            self.SendJson([{'name': bagName, 'status': ReadReviewStatus(os.path.join(self.server.rootFolder, bagName))}
                           for bagName in self.server.bagNames])
        elif requestUrl.path == '/api/bag' and self.IsKnownBag(query):
            recording = self.server.GetRecording(query['name'])
            self.SendJson({**recording.timeline,
                           'review': ReadJsonFile(os.path.join(recording.folder, REVIEW_FILE)),
                           'liveReport': ReadJsonFile(os.path.join(recording.folder, LIVE_REPORT_FILE)),
                           'navigationReport': ReadJsonFile(os.path.join(recording.folder, NAVIGATION_REPORT_FILE))})
        elif requestUrl.path == '/api/frame' and self.IsKnownBag(query):
            cameraFrames = self.server.GetRecording(query['name']).cameraFrames
            frameIndex = min(max(int(query.get('index', 0)), 0), len(cameraFrames) - 1)
            self.SendBytes(cameraFrames[frameIndex].jpeg, 'image/jpeg', cacheSeconds=3600)
        elif requestUrl.path == '/api/window' and self.IsKnownBag(query):
            recording = self.server.GetRecording(query['name'])
            self.SendJson(DescribeWindow(recording, float(query['start']), float(query['end'])))
        else:
            self.send_error(404)

    def do_POST(self):
        requestUrl = urlparse(self.path)
        query = {name: values[0] for name, values in parse_qs(requestUrl.query).items()}
        if requestUrl.path != '/api/review' or not self.IsKnownBag(query):
            self.send_error(404)
            return
        review = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if not isinstance(review.get('windowStart'), (int, float)) or not isinstance(review.get('windowEnd'),
                                                                                       (int, float)):
            self.send_error(400, 'windowStart and windowEnd must be numbers')
            return
        recording = self.server.GetRecording(query['name'])
        self.SendJson({'markdown': SaveReview(recording, review)})

    def IsKnownBag(self, query):
        return query.get('name') in self.server.bagNames

    def SendJson(self, value):
        self.SendBytes(json.dumps(value).encode(), 'application/json')

    def SendBytes(self, body, contentType, cacheSeconds=0):
        self.send_response(200)
        self.send_header('Content-Type', contentType)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', f'max-age={cacheSeconds}' if cacheSeconds else 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        pass


def main():
    if len(sys.argv) != 2 or not os.path.isdir(sys.argv[1]):
        sys.exit('usage: review_bags.py <folder with bags>')
    server = ReviewServer(os.path.realpath(sys.argv[1]))
    print(f'{len(server.bagNames)} bags, open http://{SERVER_ADDRESS}:{SERVER_PORT}')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
